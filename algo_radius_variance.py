"""User-proposed bottom-up expanding-circle + minimum dispersion clustering algorithm."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

ScoreMode = Literal["sum_sq_div_n", "mean_pair_sq"]


@dataclass(frozen=True)
class RoundSnapshot:
    round_idx: int
    radius: float
    n_clusters: int
    merges: int
    labels: np.ndarray | None = None


@dataclass(frozen=True)
class ClusterResult:
    labels: np.ndarray
    n_clusters: int
    final_radius: float
    rounds: int
    history: list[RoundSnapshot]
    score_mode: str


def brute_force_dispersion_score(
    pts: np.ndarray,
    score_mode: ScoreMode = "sum_sq_div_n",
) -> float:
    """Compute exact pairwise-squared-distance dispersion score directly from points."""
    pts = np.asarray(pts, dtype=np.float64)
    m = len(pts)
    if m <= 1:
        return 0.0
    diff = pts[:, None, :] - pts[None, :, :]
    sq = np.einsum("ijk,ijk->ij", diff, diff)
    pair_sum = 0.5 * float(np.sum(sq))
    if score_mode == "sum_sq_div_n":
        return pair_sum / m
    if score_mode == "mean_pair_sq":
        return (2.0 * pair_sum) / (m * (m - 1))
    raise ValueError(f"Unsupported score_mode: {score_mode!r}")


def merged_dispersion_score(
    count_a: int,
    sum_a: np.ndarray,
    sum_sq_a: float,
    count_b: int,
    sum_b: np.ndarray,
    sum_sq_b: float,
    score_mode: ScoreMode = "sum_sq_div_n",
) -> float:
    """O(d) exact dispersion score of merging two clusters using sufficient statistics.

    Uses sum_{i<j} ||x_i - x_j||^2 = m * (Q - ||S||^2 / m) = m * SSE.
    """
    m = count_a + count_b
    if m <= 1:
        return 0.0
    s = np.asarray(sum_a, dtype=np.float64) + np.asarray(sum_b, dtype=np.float64)
    q = float(sum_sq_a) + float(sum_sq_b)
    sse = max(0.0, q - float(np.dot(s, s)) / m)
    if score_mode == "sum_sq_div_n":
        return sse
    if score_mode == "mean_pair_sq":
        return (2.0 * sse) / (m - 1)
    raise ValueError(f"Unsupported score_mode: {score_mode!r}")


def _canonicalize_labels(active_members: dict[int, list[int]], n_samples: int) -> np.ndarray:
    """Assign cluster IDs 0..K-1 sorted by (-size, min_index) for stable coloring."""
    labels = np.empty(n_samples, dtype=np.int64)
    groups = sorted(active_members.values(), key=lambda idx: (-len(idx), min(idx)))
    for cid, idxs in enumerate(groups):
        labels[idxs] = cid
    return labels


def local_scale_distance_matrix(
    points: np.ndarray,
    k_neighbors: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute scale-invariant local k-NN normalized distance matrix.

    For each point i, its local ruler s_i is its distance to its k-th nearest neighbor.
    Normalized distance between i and j is d(i, j) / sqrt(s_i * s_j).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    n = len(pts)
    if not (1 <= k_neighbors < n):
        raise ValueError(f"k_neighbors must satisfy 1 <= k < N ({n}), got {k_neighbors}")

    sq_norms = np.einsum("ij,ij->i", pts, pts)
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (pts @ pts.T)
    np.maximum(dist_sq, 0.0, out=dist_sq)
    dist = np.sqrt(dist_sq)

    local_scales = np.maximum(np.sort(dist, axis=1)[:, k_neighbors], 1e-12)
    rel_dist = dist / np.sqrt(np.outer(local_scales, local_scales))
    np.fill_diagonal(rel_dist, np.inf)
    return rel_dist, local_scales


def radius_variance_cluster(
    points: np.ndarray,
    r_init: float,
    r_step: float,
    r_max: float | None = None,
    score_mode: ScoreMode = "sum_sq_div_n",
    stop_after_first_radius: bool = False,
    record_history: bool = True,
    record_labels: bool = True,
    distance_matrix: np.ndarray | None = None,
) -> ClusterResult:
    """Cluster points via expanding-circle neighbor search and min merged dispersion score.

    Algorithm:
    1. Start with every point as its own singleton cluster and circle radius r = r_init.
    2. In each round, traverse active clusters in deterministic order:
       - Find other active clusters within Euclidean (single-linkage) distance <= r.
       - Score each candidate merge using ``score_mode`` and merge the lowest-scoring one
         (tie-broken by smaller distance, then smaller cluster ID).
    3. Repeat rounds at the same r until a full pass produces zero merges.
    4. If ``stop_after_first_radius`` is True and at least one merge has happened, stop.
       Otherwise expand r by r_step (capped at r_max) until r_max or K == 1 is reached.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    if r_init <= 0 or r_step <= 0:
        raise ValueError("r_init and r_step must be strictly positive")
    if score_mode not in ("sum_sq_div_n", "mean_pair_sq"):
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")

    n = len(pts)
    if n == 0:
        return ClusterResult(np.empty(0, dtype=np.int64), 0, float(r_init), 0, [], score_mode)
    if n == 1:
        lbl = np.zeros(1, dtype=np.int64)
        hist = (
            [RoundSnapshot(1, float(r_init), 1, 0, lbl.copy() if record_labels else None)]
            if record_history
            else []
        )
        return ClusterResult(lbl, 1, float(r_init), 1, hist, score_mode)

    # Precompute symmetric distance matrix (single-linkage across clusters).
    # Using ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b for speed on N=1000.
    sq_norms = np.einsum("ij,ij->i", pts, pts)
    if distance_matrix is None:
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (pts @ pts.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        cluster_dist = np.sqrt(dist_sq)
    else:
        dm = np.asarray(distance_matrix, dtype=np.float64)
        if dm.shape != (n, n):
            raise ValueError(f"distance_matrix must have shape {(n, n)}, got {dm.shape}")
        cluster_dist = dm.copy()
    np.fill_diagonal(cluster_dist, np.inf)

    active = np.ones(n, dtype=bool)
    counts = np.ones(n, dtype=np.int64)
    sums = pts.copy()
    sum_sqs = sq_norms.copy()
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    r = float(r_init)
    round_idx = 0
    ever_merged = False
    n_clusters = n
    history: list[RoundSnapshot] = []

    while True:
        round_idx += 1
        merges = 0
        active_ids = np.flatnonzero(active)

        for a in active_ids:
            if not active[a]:
                continue
            cands = np.flatnonzero(active & (cluster_dist[a] <= r))
            if cands.size == 0:
                continue

            if cands.size == 1:
                b = int(cands[0])
            else:
                m_c = counts[a] + counts[cands]
                s_c = sums[a] + sums[cands]
                q_c = sum_sqs[a] + sum_sqs[cands]
                sse_c = np.maximum(0.0, q_c - np.einsum("ij,ij->i", s_c, s_c) / m_c)
                if score_mode == "sum_sq_div_n":
                    scores = sse_c
                else:
                    scores = (2.0 * sse_c) / (m_c - 1)
                dists = cluster_dist[a, cands]
                # Deterministic tie-break: (score, distance, candidate_id)
                best_pos = int(np.lexsort((cands, dists, scores))[0])
                b = int(cands[best_pos])

            # Merge cluster b into cluster a
            counts[a] += counts[b]
            sums[a] += sums[b]
            sum_sqs[a] += sum_sqs[b]
            members[a].extend(members.pop(b))
            active[b] = False

            merged_d = np.minimum(cluster_dist[a], cluster_dist[b])
            cluster_dist[a] = merged_d
            cluster_dist[:, a] = merged_d
            cluster_dist[a, a] = np.inf

            n_clusters -= 1
            merges += 1
            ever_merged = True

        if record_history:
            snap_labels = _canonicalize_labels(members, n) if record_labels else None
            history.append(
                RoundSnapshot(
                    round_idx=round_idx,
                    radius=r,
                    n_clusters=n_clusters,
                    merges=merges,
                    labels=snap_labels,
                )
            )

        if n_clusters <= 1:
            break
        if merges > 0:
            # Stay at the same radius until a full pass finds no new merges.
            continue

        if stop_after_first_radius and ever_merged:
            break
        if r_max is not None and r + 1e-12 >= r_max:
            break

        next_r = r + r_step
        if r_max is not None and next_r > r_max:
            next_r = float(r_max)
        if next_r <= r + 1e-12:
            break
        r = next_r

    final_labels = _canonicalize_labels(members, n)
    return ClusterResult(
        labels=final_labels,
        n_clusters=n_clusters,
        final_radius=r,
        rounds=round_idx,
        history=history,
        score_mode=score_mode,
    )


def local_scale_variance_cluster(
    points: np.ndarray,
    k_neighbors: int = 5,
    tau_init: float = 0.05,
    tau_step: float = 0.05,
    tau_max: float | None = None,
    score_mode: ScoreMode = "sum_sq_div_n",
    stop_after_first_radius: bool = False,
    record_history: bool = True,
    record_labels: bool = True,
) -> ClusterResult:
    """Scale-invariant variant using local k-NN ruler distance d(i,j)/sqrt(s_i*s_j)."""
    rel_dist, _ = local_scale_distance_matrix(points, k_neighbors=k_neighbors)
    return radius_variance_cluster(
        points,
        r_init=tau_init,
        r_step=tau_step,
        r_max=tau_max,
        score_mode=score_mode,
        stop_after_first_radius=stop_after_first_radius,
        record_history=record_history,
        record_labels=record_labels,
        distance_matrix=rel_dist,
    )


def radius_curve_from_history(history: list[RoundSnapshot]) -> tuple[np.ndarray, np.ndarray]:
    """Extract (radius, saturated_n_clusters) pairs from a ClusterResult.history."""
    by_radius: dict[float, int] = {}
    for snap in history:
        by_radius[round(snap.radius, 12)] = snap.n_clusters
    radii = np.array(sorted(by_radius.keys()), dtype=np.float64)
    counts = np.array([by_radius[float(k)] for k in radii], dtype=np.int64)
    return radii, counts


def cluster_purity(pred_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """Compute standard cluster purity for datasets with ground-truth labels >= 0."""
    pred = np.asarray(pred_labels)
    true = np.asarray(true_labels)
    if len(pred) == 0:
        return 0.0
    valid = true >= 0
    if not np.any(valid):
        return float("nan")
    pred_v = pred[valid]
    true_v = true[valid]
    total_correct = 0
    for cid in np.unique(pred_v):
        _, cnts = np.unique(true_v[pred_v == cid], return_counts=True)
        total_correct += int(cnts.max())
    return total_correct / len(pred_v)
