"""Classic 100-point 2D clustering stress-test datasets and ARI sweep helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from algo_radius_variance import local_scale_variance_cluster, radius_variance_cluster
from datasets import Dataset

ClassicKind = Literal[
    "vary_density",
    "bridge",
    "overlap",
    "bg_noise",
    "anisotropic",
    "spirals",
]

CLASSIC_KINDS: tuple[ClassicKind, ...] = (
    "vary_density",
    "bridge",
    "overlap",
    "bg_noise",
    "anisotropic",
    "spirals",
)


@dataclass(frozen=True)
class SweepResult:
    radii: np.ndarray
    k_counts: np.ndarray
    full_aris: np.ndarray
    valid_aris: np.ndarray
    best_idx: int
    best_radius: float
    best_k: int
    best_full_ari: float
    best_valid_ari: float
    best_labels: np.ndarray


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index implemented in pure NumPy.

    Any negative labels (e.g., -1 for noise) are treated as their own category.
    """
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    if t.shape != p.shape:
        raise ValueError(f"Shape mismatch: {t.shape} vs {p.shape}")
    n = len(t)
    if n < 2:
        return 1.0

    _, t_idx = np.unique(t, return_inverse=True)
    _, p_idx = np.unique(p, return_inverse=True)
    cont = np.zeros((int(t_idx.max()) + 1, int(p_idx.max()) + 1), dtype=np.int64)
    np.add.at(cont, (t_idx, p_idx), 1)

    def comb2(arr: np.ndarray | int):
        return arr * (arr - 1) // 2

    sum_comb = int(comb2(cont).sum())
    sum_a = int(comb2(cont.sum(axis=1)).sum())
    sum_b = int(comb2(cont.sum(axis=0)).sum())
    total = n * (n - 1) // 2

    expected = (sum_a * sum_b) / total
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb - expected) < 1e-12 else 0.0
    return float((sum_comb - expected) / denom)


def _shuffle(
    rng: np.random.Generator, points: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = rng.permutation(len(points))
    return points[order].astype(np.float64, copy=False), labels[order].astype(
        np.int64, copy=False
    )


def generate_classic_2d(kind: ClassicKind, seed: int = 42) -> Dataset:
    """Generate one of 6 classic 100-point 2D stress-test datasets using a local RNG."""
    rng = np.random.default_rng(seed)

    if kind == "vary_density":
        c0 = rng.normal([2.2, 5.0], 0.22, (34, 2))
        c1 = rng.normal([4.0, 5.0], 0.40, (33, 2))
        c2 = rng.normal([8.2, 5.0], 1.45, (33, 2))
        pts, lbl = _shuffle(
            rng,
            np.vstack([c0, c1, c2]),
            np.array([0] * 34 + [1] * 33 + [2] * 33, dtype=np.int64),
        )
        return Dataset(pts, lbl, name=kind, dim=2, seed=seed, n_samples=100)

    if kind == "bridge":
        b0 = rng.normal([2.2, 5.0], 0.70, (47, 2))
        b1 = rng.normal([7.8, 5.0], 0.70, (48, 2))
        br = np.column_stack(
            [
                np.linspace(3.7, 6.3, 5),
                5.0 + np.array([0.05, -0.06, 0.04, -0.05, 0.03]),
            ]
        )
        pts, lbl = _shuffle(
            rng,
            np.vstack([b0, b1, br]),
            np.array([0] * 47 + [1] * 48 + [-1] * 5, dtype=np.int64),
        )
        return Dataset(pts, lbl, name=kind, dim=2, seed=seed, n_samples=100)

    if kind == "overlap":
        o0 = rng.normal([3.2, 4.0], 0.95, (34, 2))
        o1 = rng.normal([6.0, 4.0], 0.95, (33, 2))
        o2 = rng.normal([4.6, 6.4], 0.95, (33, 2))
        pts, lbl = _shuffle(
            rng,
            np.vstack([o0, o1, o2]),
            np.array([0] * 34 + [1] * 33 + [2] * 33, dtype=np.int64),
        )
        return Dataset(pts, lbl, name=kind, dim=2, seed=seed, n_samples=100)

    if kind == "bg_noise":
        n0 = rng.normal([2.3, 2.5], 0.55, (26, 2))
        n1 = rng.normal([7.7, 2.7], 0.55, (26, 2))
        n2 = rng.normal([5.0, 7.6], 0.55, (26, 2))
        bg = rng.uniform(0.0, 10.0, (22, 2))
        pts, lbl = _shuffle(
            rng,
            np.vstack([n0, n1, n2, bg]),
            np.array([0] * 26 + [1] * 26 + [2] * 26 + [-1] * 22, dtype=np.int64),
        )
        return Dataset(pts, lbl, name=kind, dim=2, seed=seed, n_samples=100)

    if kind == "anisotropic":
        rot = np.array([[0.75, 0.66], [-0.66, 0.75]], dtype=np.float64)
        scale = np.array([2.3, 0.14], dtype=np.float64)
        normal = np.array([0.66, 0.75], dtype=np.float64)
        c1 = np.array([5.0, 5.0], dtype=np.float64)
        a0 = (rng.normal(0.0, 1.0, (34, 2)) * scale) @ rot.T + (c1 - 0.90 * normal)
        a1 = (rng.normal(0.0, 1.0, (33, 2)) * scale) @ rot.T + c1
        a2 = (rng.normal(0.0, 1.0, (33, 2)) * scale) @ rot.T + (c1 + 0.90 * normal)
        pts, lbl = _shuffle(
            rng,
            np.vstack([a0, a1, a2]),
            np.array([0] * 34 + [1] * 33 + [2] * 33, dtype=np.int64),
        )
        return Dataset(pts, lbl, name=kind, dim=2, seed=seed, n_samples=100)

    if kind == "spirals":
        t = np.linspace(0.6, 3.6 * np.pi, 50)
        s0 = np.column_stack([0.35 * t * np.cos(t), 0.35 * t * np.sin(t)]) + rng.normal(
            0.0, 0.14, (50, 2)
        )
        s1 = np.column_stack([-0.35 * t * np.cos(t), -0.35 * t * np.sin(t)]) + rng.normal(
            0.0, 0.14, (50, 2)
        )
        pts, lbl = _shuffle(
            rng,
            np.vstack([s0, s1]),
            np.array([0] * 50 + [1] * 50, dtype=np.int64),
        )
        return Dataset(pts, lbl, name=kind, dim=2, seed=seed, n_samples=100)

    raise ValueError(f"Unsupported classic 2D dataset kind: {kind!r}")


def sweep_oracle_best(
    ds: Dataset,
    n_steps: int = 80,
    max_span_ratio: float = 0.45,
) -> SweepResult:
    """Sweep radius r exhaustively and find the oracle-best full ARI snapshot."""
    span = float(np.ptp(ds.points, axis=0).max())
    max_r = max_span_ratio * span
    step = max_r / n_steps

    res = radius_variance_cluster(
        ds.points,
        r_init=step,
        r_step=step,
        r_max=max_r,
        score_mode="sum_sq_div_n",
        record_history=True,
        record_labels=True,
    )

    valid = ds.labels >= 0
    radii_list: list[float] = []
    k_list: list[int] = []
    full_list: list[float] = []
    valid_list: list[float] = []
    labels_list: list[np.ndarray] = []

    for snap in res.history:
        if snap.merges == 0 or snap.n_clusters == 1:
            assert snap.labels is not None
            radii_list.append(float(snap.radius))
            k_list.append(int(snap.n_clusters))
            full_list.append(adjusted_rand_index(ds.labels, snap.labels))
            valid_list.append(adjusted_rand_index(ds.labels[valid], snap.labels[valid]))
            labels_list.append(snap.labels)

    radii = np.array(radii_list, dtype=np.float64)
    k_counts = np.array(k_list, dtype=np.int64)
    full_aris = np.array(full_list, dtype=np.float64)
    valid_aris = np.array(valid_list, dtype=np.float64)
    best_idx = int(np.argmax(full_aris))

    return SweepResult(
        radii=radii,
        k_counts=k_counts,
        full_aris=full_aris,
        valid_aris=valid_aris,
        best_idx=best_idx,
        best_radius=float(radii[best_idx]),
        best_k=int(k_counts[best_idx]),
        best_full_ari=float(full_aris[best_idx]),
        best_valid_ari=float(valid_aris[best_idx]),
        best_labels=labels_list[best_idx],
    )


def sweep_local_scale_best(
    ds: Dataset,
    k_neighbors: int = 5,
    n_steps: int = 90,
    max_tau: float = 3.5,
) -> SweepResult:
    """Sweep dimensionless threshold tau for local-scale clustering and return oracle-best ARI."""
    step = max_tau / n_steps
    res = local_scale_variance_cluster(
        ds.points,
        k_neighbors=k_neighbors,
        tau_init=step,
        tau_step=step,
        tau_max=max_tau,
        score_mode="sum_sq_div_n",
        record_history=True,
        record_labels=True,
    )

    valid = ds.labels >= 0
    radii_list: list[float] = []
    k_list: list[int] = []
    full_list: list[float] = []
    valid_list: list[float] = []
    labels_list: list[np.ndarray] = []

    for snap in res.history:
        if snap.merges == 0 or snap.n_clusters == 1:
            assert snap.labels is not None
            radii_list.append(float(snap.radius))
            k_list.append(int(snap.n_clusters))
            full_list.append(adjusted_rand_index(ds.labels, snap.labels))
            valid_list.append(adjusted_rand_index(ds.labels[valid], snap.labels[valid]))
            labels_list.append(snap.labels)

    radii = np.array(radii_list, dtype=np.float64)
    k_counts = np.array(k_list, dtype=np.int64)
    full_aris = np.array(full_list, dtype=np.float64)
    valid_aris = np.array(valid_list, dtype=np.float64)
    best_idx = int(np.argmax(full_aris))

    return SweepResult(
        radii=radii,
        k_counts=k_counts,
        full_aris=full_aris,
        valid_aris=valid_aris,
        best_idx=best_idx,
        best_radius=float(radii[best_idx]),
        best_k=int(k_counts[best_idx]),
        best_full_ari=float(full_aris[best_idx]),
        best_valid_ari=float(valid_aris[best_idx]),
        best_labels=labels_list[best_idx],
    )
