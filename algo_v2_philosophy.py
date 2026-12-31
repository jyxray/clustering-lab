"""V2 clustering algorithm implementing the user's philosophy axioms:
1. Honest rejection of unstructured data (Hopkins statistic gate).
2. Robust high-confidence core skeletons (local k-NN ruler + mutual k-NN + SNN + scale consistency).
3. Competitive assignment of border points using core points' own rulers only (noise rejection).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class V2ClusterResult:
    labels: np.ndarray
    core_mask: np.ndarray
    n_clusters: int
    n_noise: int
    hopkins: float
    refused: bool
    trust_edge_count: int
    assign_margins: np.ndarray


def _pairwise_euclidean(points: np.ndarray) -> np.ndarray:
    sq = np.einsum("ij,ij->i", points, points)
    dist_sq = sq[:, None] + sq[None, :] - 2.0 * (points @ points.T)
    np.maximum(dist_sq, 0.0, out=dist_sq)
    return np.sqrt(dist_sq)


def hopkins_statistic(
    points: np.ndarray,
    n_trials: int = 40,
    seed: int = 104729,
) -> float:
    """Compute the d-dimensional Hopkins cluster-tendency statistic.

    Uses a dedicated prime default seed (104729) so it never collides with
    common synthetic dataset seeds such as 42.
    Values near 0.5 indicate uniform randomness; values well above 0.5 indicate clustering.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    n, d = pts.shape
    if n < 2:
        return 0.5

    m = max(5, min(25, int(0.15 * n)))
    m = min(m, n)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)

    dist = _pairwise_euclidean(pts)
    np.fill_diagonal(dist, np.inf)
    nn_real_pow = dist.min(axis=1) ** d

    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_trials):
        idx = rng.choice(n, size=m, replace=False)
        w = float(nn_real_pow[idx].sum())
        u_pts = rng.uniform(lo, hi, size=(m, d))
        # Compute Euclidean distance from sampled uniform points to real points
        diff = u_pts[:, None, :] - pts[None, :, :]
        du = np.linalg.norm(diff, axis=-1)
        u = float((du.min(axis=1) ** d).sum())
        denom = u + w
        vals.append(u / denom if denom > 0.0 else 0.5)
    return float(np.mean(vals))


def cluster_v2(
    points: np.ndarray,
    k: int = 9,
    min_snn: int = 4,
    scale_ratio_max: float = 2.2,
    min_core_size: int = 7,
    assign_tau: float = 1.05,
    hopkins_thresh: float = 0.58,
    hopkins_seed: int = 104729,
) -> V2ClusterResult:
    """Cluster 2D/3D points using one fixed zero-tuning philosophy-driven pipeline."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    n = len(pts)
    if n == 0 or k >= n:
        return V2ClusterResult(
            labels=np.full(n, -1, dtype=np.int64),
            core_mask=np.zeros(n, dtype=bool),
            n_clusters=0,
            n_noise=n,
            hopkins=0.5,
            refused=True,
            trust_edge_count=0,
            assign_margins=np.full(n, np.nan, dtype=np.float64),
        )

    # Stage 1: Honest Gate (Hopkins statistic)
    h = hopkins_statistic(pts, seed=hopkins_seed)
    if h < hopkins_thresh:
        return V2ClusterResult(
            labels=np.full(n, -1, dtype=np.int64),
            core_mask=np.zeros(n, dtype=bool),
            n_clusters=0,
            n_noise=n,
            hopkins=h,
            refused=True,
            trust_edge_count=0,
            assign_margins=np.full(n, np.nan, dtype=np.float64),
        )

    # Stage 2: Local Ruler + Mutual k-NN + Shared Nearest Neighbors + Scale Consistency
    dist = _pairwise_euclidean(pts)
    order = np.argsort(dist, axis=1)
    knn = order[:, 1 : k + 1]
    s_k = np.maximum(dist[np.arange(n), knn[:, -1]], 1e-12)

    adj = np.zeros((n, n), dtype=np.int16)
    adj[np.arange(n)[:, None], knn] = 1
    mutual = (adj & adj.T).astype(bool)
    snn = adj @ adj.T

    scale_ratio = np.maximum(s_k[:, None], s_k[None, :]) / np.minimum(
        s_k[:, None], s_k[None, :]
    )
    trust = mutual & (snn >= min_snn) & (scale_ratio <= scale_ratio_max)
    trust_edge_count = int(np.triu(trust, 1).sum())

    # Stage 3: High-Confidence Core Skeletons (connected components of trust graph)
    visited = np.zeros(n, dtype=bool)
    components: list[list[int]] = []
    for i in range(n):
        if visited[i] or not np.any(trust[i]):
            continue
        comp: list[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(trust[u] & (~visited)):
                visited[v] = True
                stack.append(int(v))
        if len(comp) >= min_core_size:
            components.append(comp)

    if not components:
        return V2ClusterResult(
            labels=np.full(n, -1, dtype=np.int64),
            core_mask=np.zeros(n, dtype=bool),
            n_clusters=0,
            n_noise=n,
            hopkins=h,
            refused=True,
            trust_edge_count=trust_edge_count,
            assign_margins=np.full(n, np.nan, dtype=np.float64),
        )

    # Canonicalize core cluster IDs by (-size, min_index)
    components.sort(key=lambda idx: (-len(idx), min(idx)))
    core_labels = np.full(n, -1, dtype=np.int64)
    for cid, comp in enumerate(components):
        core_labels[comp] = cid
    k_clusters = len(components)
    core_mask = core_labels >= 0

    # Stage 4: Competitive Assignment Using Core Points' Own Rulers Only
    labels = core_labels.copy()
    assign_margins = np.full(n, np.nan, dtype=np.float64)
    core_idx = np.flatnonzero(core_mask)
    non_core = np.flatnonzero(~core_mask)

    for i in non_core:
        # Use ONLY core j's ruler s_k[j] so isolated noise cannot borrow its own giant ruler.
        d_rel = dist[i, core_idx] / s_k[core_idx]
        scores: list[tuple[float, int]] = []
        for c in range(k_clusters):
            m = core_labels[core_idx] == c
            sc = float(np.sort(d_rel[m])[:2].mean())
            scores.append((sc, c))
        scores.sort()
        best_sc, best_c = scores[0]
        if best_sc <= assign_tau:
            labels[i] = best_c
            if k_clusters >= 2:
                second_sc = scores[1][0]
                assign_margins[i] = (second_sc - best_sc) / max(second_sc, 1e-12)

    return V2ClusterResult(
        labels=labels,
        core_mask=core_mask,
        n_clusters=k_clusters,
        n_noise=int(np.sum(labels == -1)),
        hopkins=h,
        refused=False,
        trust_edge_count=trust_edge_count,
        assign_margins=assign_margins,
    )
