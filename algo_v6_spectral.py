"""V6 unified zero-tuning clustering engine: Self-Tuning Spectral + O(1/N) eigengap.

Simplifies V5 (443 lines, 3 competing views + stitching + VB-MS) down to a single
coherent spectral pipeline (~160 lines) while keeping exact scale/rotation invariance
and improving 10-seed stability on 2D/3D benchmarks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from algo_v2_philosophy import hopkins_statistic


@dataclass(frozen=True)
class V6ClusterResult:
    labels: np.ndarray
    n_clusters: int
    n_noise: int
    hopkins: float
    refused: bool
    mode: str  # "refused", "spectral", or "whitened_spectral"
    runtime_ms: float


def _pairwise_euclidean(pts: np.ndarray) -> np.ndarray:
    sq = np.einsum("ij,ij->i", pts, pts)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (pts @ pts.T), 0.0))
    np.fill_diagonal(d, 0.0)
    return d


def _canonicalize_keep_noise(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Re-number non-negative cluster IDs 0..K-1 sorted by (-size, min_index)."""
    uniq = [int(c) for c in np.unique(labels) if c >= 0]
    uniq.sort(key=lambda c: (-int(np.sum(labels == c)), int(np.flatnonzero(labels == c)[0])))
    out = np.full(len(labels), -1, dtype=np.int64)
    for new_c, old_c in enumerate(uniq):
        out[labels == old_c] = new_c
    return out, len(uniq)


def _kmeans_det(x: np.ndarray, k: int, n_iter: int = 30) -> np.ndarray:
    """Deterministic furthest-first seeded k-means on unit-norm spectral embeddings."""
    n = len(x)
    c_idx = [int(np.argmax(np.linalg.norm(x - x.mean(axis=0), axis=1)))]
    for _ in range(1, k):
        dmin = np.min(np.linalg.norm(x[:, None, :] - x[c_idx][None, :, :], axis=-1), axis=1)
        c_idx.append(int(np.argmax(dmin)))
    centers = x[c_idx].copy()
    lbl = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        d = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=-1)
        nl = np.argmin(d, axis=1)
        if np.array_equal(nl, lbl):
            break
        lbl = nl
        for c in range(k):
            m = lbl == c
            if np.any(m):
                centers[c] = x[m].mean(axis=0)
    return lbl


def _refused_v6(n: int, hopkins: float, t0: float) -> V6ClusterResult:
    return V6ClusterResult(
        labels=np.full(n, -1, dtype=np.int64),
        n_clusters=0,
        n_noise=n,
        hopkins=float(hopkins),
        refused=True,
        mode="refused",
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )


def cluster_v6(
    points: np.ndarray,
    hopkins_thresh: float = 0.58,
    noise_ratio: float = 2.3,
    max_k: int = 8,
    hopkins_seed: int = 104729,
) -> V6ClusterResult:
    """Cluster any 2D/3D/high-D point cloud with one self-tuning spectral pipeline."""
    t0 = time.perf_counter()
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D array (N, D), got shape {pts.shape}")
    n, d = pts.shape
    if n < 8 or d < 2:
        return _refused_v6(n, 0.5, t0)

    # 1. Coherent elongated-strip whitening (exact scale & rotation invariant)
    xc_g = pts - pts.mean(axis=0)
    ev_g, ec_g = np.linalg.eigh((xc_g.T @ xc_g) / n)
    s_g = np.sqrt(np.maximum(ev_g, 1e-12))
    g_aspect = float(s_g[-1] / s_g[0])
    v_glob = ec_g[:, -1]

    work = pts
    mode = "spectral"
    if g_aspect >= 2.1:
        d0 = _pairwise_euclidean(pts)
        k_loc = min(6, n - 1)
        nn = np.argpartition(d0, k_loc, axis=1)[:, : k_loc + 1]
        local_pts = pts[nn]
        lc = local_pts - local_pts.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", lc, lc) / lc.shape[1]
        lev, lec = np.linalg.eigh(cov)
        v_loc = lec[:, :, -1]
        loc_asp = np.sqrt(np.maximum(lev[:, -1], 1e-12) / np.maximum(lev[:, -2], 1e-12))
        if float(np.median(np.abs(v_loc @ v_glob))) >= 0.85 and float(np.median(loc_asp)) >= 1.9:
            scale_vec = s_g.copy()
            scale_vec[-1] *= 2.5
            work = (xc_g @ ec_g) / scale_vec[None, :]
            mode = "whitened_spectral"

    # 2. Honest gate: Hopkins test on work frame (exact rotation invariance for parallel strips)
    h = hopkins_statistic(work, seed=hopkins_seed)
    if h < hopkins_thresh:
        return _refused_v6(n, h, t0)

    # 3. Local-ruler scale sigma_i & outlier gate (scale & density invariant)
    dist = _pairwise_euclidean(work)
    ks = min(max(5, int(round(0.48 * np.sqrt(n)))), n - 1)
    order = np.argsort(dist, axis=1)
    sigma = np.maximum(dist[np.arange(n), order[:, ks]], 1e-12)

    nn_med_sigma = np.median(sigma[order[:, 1 : ks + 1]], axis=1)
    core_idx = np.flatnonzero((sigma / np.maximum(nn_med_sigma, 1e-12)) <= noise_ratio)
    if len(core_idx) < 8:
        return _refused_v6(n, h, t0)

    # 4. Self-tuning sparse Gaussian affinity + O(1/N) relative-eigengap spectral cut
    dc = dist[np.ix_(core_idx, core_idx)]
    sc = sigma[core_idx]
    nc = len(core_idx)
    m = min(max(6, int(round(0.65 * np.sqrt(nc)))), nc - 1)

    w_full = np.exp(-(dc * dc) / (sc[:, None] * sc[None, :])).astype(np.float32)
    np.fill_diagonal(w_full, 0.0)
    ord_c = np.argsort(dc, axis=1)[:, 1 : m + 1]
    mask = np.zeros((nc, nc), dtype=bool)
    mask[np.arange(nc)[:, None], ord_c] = True
    mask |= mask.T
    w = np.where(mask, w_full, np.float32(0.0))

    deg = w.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(
        np.float32
    )
    sym = (w * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    evals, evecs = np.linalg.eigh(sym)
    evals = evals[::-1].astype(np.float64)
    evecs = evecs[:, ::-1].astype(np.float64)

    tau_zero = 0.1 / nc  # O(1/N) Fiedler scaling law
    lap = np.clip(1.0 - evals[: max_k + 1], 0.0, 2.0)
    k_upper = min(max_k + 1, len(lap))
    if k_upper <= 2:
        return _refused_v6(n, h, t0)
    scores = [(lap[k] - lap[k - 1]) / max(lap[k - 1], tau_zero) for k in range(2, k_upper)]
    best_k = int(np.argmax(scores)) + 2

    u = evecs[:, :best_k]
    u_norm = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    lbl_c = _kmeans_det(u_norm, best_k)

    raw_labels = np.full(n, -1, dtype=np.int64)
    raw_labels[core_idx] = lbl_c
    labels, k_found = _canonicalize_keep_noise(raw_labels)

    return V6ClusterResult(
        labels=labels,
        n_clusters=k_found,
        n_noise=int(np.sum(labels == -1)),
        hopkins=float(h),
        refused=(k_found == 0),
        mode=mode,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )
