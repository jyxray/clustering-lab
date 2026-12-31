"""V3 multi-perspective clustering suite combining the user's complete philosophy:

1. Honest rejection (Hopkins statistic gate).
2. Perspective A ("isotropic"): V2 mutual k-NN + SNN + core-ruler competitive assignment.
3. Perspective B ("tangent"): Local least-squares principal tangent metric (works in 2D & 3D).
4. Perspective C ("peaks"): Smooth Gaussian KDE peak-climbing for soft-overlapping blobs.
"""

from __future__ import annotations

import numpy as np

from algo_v2_philosophy import V2ClusterResult, cluster_v2, hopkins_statistic


def _pairwise_euclidean(points: np.ndarray) -> np.ndarray:
    sq = np.einsum("ij,ij->i", points, points)
    dist_sq = sq[:, None] + sq[None, :] - 2.0 * (points @ points.T)
    np.maximum(dist_sq, 0.0, out=dist_sq)
    return np.sqrt(dist_sq)


def local_tangent_distance_matrix(
    points: np.ndarray,
    k_dir: int = 5,
    beta: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant directional distance via local least-squares tangent fitting.

    For each point i, fits the principal eigenvector v1[i] on {i} U N_{k_dir}(i)
    via covariance eigen-decomposition (equivalent to total least squares line fit).
    Perpendicular deviations are penalized by gamma[i] = 1 + beta * alpha[i]^2,
    where anisotropy alpha[i] = 1 - lambda_2 / lambda_1 in [0, 1].

    Works seamlessly in 2D, 3D, and higher dimensions.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    n, d = pts.shape
    if n < 2 or d < 2:
        raise ValueError(f"Expected n >= 2 and d >= 2, got shape {pts.shape}")

    kd = min(k_dir, n - 1)
    dist = _pairwise_euclidean(pts)
    order = np.argsort(dist, axis=1)

    v1 = np.zeros((n, d), dtype=np.float64)
    gamma = np.ones(n, dtype=np.float64)
    for i in range(n):
        idx = order[i, : kd + 1]
        centered = pts[idx] - pts[idx].mean(axis=0)
        cov = (centered.T @ centered) / len(idx)
        evals, evecs = np.linalg.eigh(cov)
        lam1 = max(float(evals[-1]), 1e-12)
        lam2 = max(float(evals[-2]), 0.0)
        alpha = float(np.clip(1.0 - lam2 / lam1, 0.0, 1.0))
        v1[i] = evecs[:, -1]
        gamma[i] = 1.0 + beta * (alpha ** 2)

    diff = pts[None, :, :] - pts[:, None, :]  # (n, n, d): pts[j] - pts[i]
    proj = np.einsum("ijd,id->ij", diff, v1)
    dist_sq = np.einsum("ijd,ijd->ij", diff, diff)
    perp_sq = np.maximum(dist_sq - proj * proj, 0.0)
    d_dir = np.sqrt(proj * proj + (gamma[:, None] ** 2) * perp_sq)

    d_sym = np.maximum(d_dir, d_dir.T)
    np.fill_diagonal(d_sym, 0.0)
    return d_sym, v1, gamma


def cluster_v3_tangent(
    points: np.ndarray,
    k: int | None = None,
    min_snn: int | None = None,
    k_dir: int = 5,
    beta: float = 4.0,
    scale_ratio_max: float = 2.4,
    min_core_size: int = 7,
    assign_tau: float = 1.15,
    hopkins_thresh: float = 0.58,
    hopkins_seed: int = 104729,
    precomputed_hopkins: float | None = None,
) -> V2ClusterResult:
    """Directional manifold clustering using local tangent metric + mutual k-NN + SNN."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    n = len(pts)
    if n < 2:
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

    k_eff = max(9, int(round(0.9 * np.sqrt(n)))) if k is None else k
    k_eff = min(k_eff, n - 1)
    min_snn_eff = max(4, int(round(0.44 * k_eff))) if min_snn is None else min_snn

    h = (
        float(precomputed_hopkins)
        if precomputed_hopkins is not None
        else hopkins_statistic(pts, seed=hopkins_seed)
    )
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

    d_tan, _, _ = local_tangent_distance_matrix(pts, k_dir=k_dir, beta=beta)
    order = np.argsort(d_tan, axis=1)
    knn = order[:, 1 : k_eff + 1]
    s_k = np.maximum(d_tan[np.arange(n), knn[:, -1]], 1e-12)

    adj = np.zeros((n, n), dtype=np.int16)
    adj[np.arange(n)[:, None], knn] = 1
    mutual = (adj & adj.T).astype(bool)
    snn = adj @ adj.T

    scale_ratio = np.maximum(s_k[:, None], s_k[None, :]) / np.minimum(
        s_k[:, None], s_k[None, :]
    )
    trust = mutual & (snn >= min_snn_eff) & (scale_ratio <= scale_ratio_max)
    trust_edge_count = int(np.triu(trust, 1).sum())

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

    components.sort(key=lambda idx: (-len(idx), min(idx)))
    core_labels = np.full(n, -1, dtype=np.int64)
    for cid, comp in enumerate(components):
        core_labels[comp] = cid
    k_clusters = len(components)
    core_mask = core_labels >= 0

    labels = core_labels.copy()
    assign_margins = np.full(n, np.nan, dtype=np.float64)
    core_idx = np.flatnonzero(core_mask)
    non_core = np.flatnonzero(~core_mask)

    for i in non_core:
        d_rel = d_tan[i, core_idx] / s_k[core_idx]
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


def cluster_v3_peaks(
    points: np.ndarray,
    bw_k: int = 5,
    climb_k: int = 8,
    min_cluster_size: int = 6,
    noise_rho_ratio: float = 0.20,
    hopkins_thresh: float = 0.58,
    hopkins_seed: int = 104729,
    precomputed_hopkins: float | None = None,
) -> V2ClusterResult:
    """Smooth Gaussian KDE peak-climbing view for separating soft-overlapping clusters."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    n = len(pts)
    if n < 2:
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

    h = (
        float(precomputed_hopkins)
        if precomputed_hopkins is not None
        else hopkins_statistic(pts, seed=hopkins_seed)
    )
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

    dist = _pairwise_euclidean(pts)
    order = np.argsort(dist, axis=1)
    bw = float(np.median(dist[np.arange(n), order[:, min(bw_k, n - 1)]]))
    bw = max(bw, 1e-12)
    rho = np.exp(-0.5 * (dist / bw) ** 2).sum(axis=1)

    ck = min(climb_k, n - 1)
    parent = np.arange(n, dtype=np.int64)
    for i in range(n):
        nbrs = order[i, 1 : ck + 1]
        best = nbrs[int(np.argmax(rho[nbrs]))]
        if rho[best] > rho[i]:
            parent[i] = int(best)

    basin = np.arange(n, dtype=np.int64)
    for _ in range(n):
        nxt = parent[basin]
        if np.array_equal(nxt, basin):
            break
        basin = nxt

    uniq, cnts = np.unique(basin, return_counts=True)
    labels = np.full(n, -1, dtype=np.int64)
    core_mask = np.zeros(n, dtype=bool)
    cid = 0
    for peak_id, cnt in sorted(zip(uniq, cnts), key=lambda x: (-int(x[1]), int(x[0]))):
        if cnt < min_cluster_size:
            continue
        mask = basin == peak_id
        pk_rho = float(rho[peak_id])
        keep = mask & (rho >= noise_rho_ratio * pk_rho)
        if int(keep.sum()) >= min_cluster_size:
            labels[keep] = cid
            core_mask[keep & (rho >= 0.50 * pk_rho)] = True
            cid += 1

    if cid == 0:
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

    return V2ClusterResult(
        labels=labels,
        core_mask=core_mask,
        n_clusters=cid,
        n_noise=int(np.sum(labels == -1)),
        hopkins=h,
        refused=False,
        trust_edge_count=0,
        assign_margins=np.full(n, np.nan, dtype=np.float64),
    )


def cluster_v3_suite(
    points: np.ndarray,
    hopkins_thresh: float = 0.58,
    hopkins_seed: int = 104729,
) -> dict[str, V2ClusterResult]:
    """Run all three perspectives side-by-side sharing a single Hopkins gate."""
    pts = np.asarray(points, dtype=np.float64)
    h = hopkins_statistic(pts, seed=hopkins_seed)
    iso = cluster_v2(pts, hopkins_thresh=hopkins_thresh, hopkins_seed=hopkins_seed)
    tan = cluster_v3_tangent(
        pts, hopkins_thresh=hopkins_thresh, hopkins_seed=hopkins_seed, precomputed_hopkins=h
    )
    pks = cluster_v3_peaks(
        pts, hopkins_thresh=hopkins_thresh, hopkins_seed=hopkins_seed, precomputed_hopkins=h
    )
    return {"isotropic": iso, "tangent": tan, "peaks": pks}
