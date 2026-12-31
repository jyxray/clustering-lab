"""Deterministic 2D and 3D synthetic point-cloud generators for clustering study."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

Kind2D = Literal["uniform", "blobs", "moons", "circles"]
Kind3D = Literal["uniform", "blobs", "rings", "helix"]

KINDS_2D: tuple[Kind2D, ...] = ("uniform", "blobs", "moons", "circles")
KINDS_3D: tuple[Kind3D, ...] = ("uniform", "blobs", "rings", "helix")


@dataclass(frozen=True)
class Dataset:
    points: np.ndarray
    labels: np.ndarray
    name: str
    dim: int
    seed: int
    n_samples: int


def dataset_checksum(points: np.ndarray) -> str:
    """Return the first 8 hex characters of SHA-256 over rounded point coordinates."""
    rounded = np.ascontiguousarray(np.round(points, 8), dtype=np.float64)
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:8]


def _split_counts(n_samples: int, n_groups: int) -> list[int]:
    """Partition n_samples as evenly as possible into n_groups summing to n_samples."""
    if n_samples < 0 or n_groups <= 0:
        raise ValueError("n_samples must be >= 0 and n_groups must be > 0")
    base, rem = divmod(n_samples, n_groups)
    return [base + (1 if i < rem else 0) for i in range(n_groups)]


def _shuffle(
    rng: np.random.Generator, points: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = rng.permutation(len(points))
    return points[order].astype(np.float64, copy=False), labels[order].astype(
        np.int64, copy=False
    )


def generate_2d(kind: Kind2D, n_samples: int, seed: int = 42) -> Dataset:
    """Generate a reproducible 2D synthetic dataset using a local RNG."""
    rng = np.random.default_rng(seed)

    if kind == "uniform":
        points = rng.uniform(0.0, 10.0, size=(n_samples, 2))
        labels = np.full(n_samples, -1, dtype=np.int64)
        return Dataset(
            points=points.astype(np.float64, copy=False),
            labels=labels,
            name="uniform",
            dim=2,
            seed=seed,
            n_samples=n_samples,
        )

    if kind == "blobs":
        centers = np.array(
            [[2.5, 2.5], [7.5, 2.8], [3.0, 7.6], [7.6, 7.4]], dtype=np.float64
        )
        stds = [0.65, 0.75, 0.60, 0.70]
        counts = _split_counts(n_samples, len(centers))
        pts_list = [
            rng.normal(loc=c, scale=s, size=(cnt, 2))
            for c, s, cnt in zip(centers, stds, counts)
        ]
        lbl_list = [np.full(cnt, i, dtype=np.int64) for i, cnt in enumerate(counts)]
        points, labels = _shuffle(rng, np.vstack(pts_list), np.concatenate(lbl_list))
        return Dataset(
            points=points,
            labels=labels,
            name="blobs",
            dim=2,
            seed=seed,
            n_samples=n_samples,
        )

    if kind == "moons":
        n_upper, n_lower = _split_counts(n_samples, 2)
        t_up = rng.uniform(0.0, np.pi, size=n_upper)
        t_lo = rng.uniform(0.0, np.pi, size=n_lower)
        upper = np.column_stack([np.cos(t_up), np.sin(t_up)])
        lower = np.column_stack([1.0 - np.cos(t_lo), 1.0 - np.sin(t_lo) - 0.5])
        points = np.vstack([upper, lower]) + rng.normal(
            0.0, 0.08, size=(n_samples, 2)
        )
        labels = np.concatenate(
            [
                np.zeros(n_upper, dtype=np.int64),
                np.ones(n_lower, dtype=np.int64),
            ]
        )
        points, labels = _shuffle(rng, points, labels)
        return Dataset(
            points=points,
            labels=labels,
            name="moons",
            dim=2,
            seed=seed,
            n_samples=n_samples,
        )

    if kind == "circles":
        n_inner, n_outer = _split_counts(n_samples, 2)
        theta_in = rng.uniform(0.0, 2.0 * np.pi, size=n_inner)
        theta_out = rng.uniform(0.0, 2.0 * np.pi, size=n_outer)
        inner = np.column_stack([1.2 * np.cos(theta_in), 1.2 * np.sin(theta_in)])
        outer = np.column_stack([3.0 * np.cos(theta_out), 3.0 * np.sin(theta_out)])
        points = np.vstack([inner, outer]) + rng.normal(
            0.0, 0.14, size=(n_samples, 2)
        )
        labels = np.concatenate(
            [
                np.zeros(n_inner, dtype=np.int64),
                np.ones(n_outer, dtype=np.int64),
            ]
        )
        points, labels = _shuffle(rng, points, labels)
        return Dataset(
            points=points,
            labels=labels,
            name="circles",
            dim=2,
            seed=seed,
            n_samples=n_samples,
        )

    raise ValueError(f"Unsupported 2D dataset kind: {kind!r}")


def generate_3d(kind: Kind3D, n_samples: int, seed: int = 42) -> Dataset:
    """Generate a reproducible 3D synthetic dataset using a local RNG."""
    rng = np.random.default_rng(seed)

    if kind == "uniform":
        points = rng.uniform(0.0, 10.0, size=(n_samples, 3))
        labels = np.full(n_samples, -1, dtype=np.int64)
        return Dataset(
            points=points.astype(np.float64, copy=False),
            labels=labels,
            name="uniform",
            dim=3,
            seed=seed,
            n_samples=n_samples,
        )

    if kind == "blobs":
        centers = np.array(
            [
                [2.2, 2.2, 2.2],
                [7.8, 2.5, 3.0],
                [2.8, 7.6, 7.2],
                [7.5, 7.5, 7.8],
            ],
            dtype=np.float64,
        )
        stds = [0.75, 0.80, 0.70, 0.75]
        counts = _split_counts(n_samples, len(centers))
        pts_list = [
            rng.normal(loc=c, scale=s, size=(cnt, 3))
            for c, s, cnt in zip(centers, stds, counts)
        ]
        lbl_list = [np.full(cnt, i, dtype=np.int64) for i, cnt in enumerate(counts)]
        points, labels = _shuffle(rng, np.vstack(pts_list), np.concatenate(lbl_list))
        return Dataset(
            points=points,
            labels=labels,
            name="blobs",
            dim=3,
            seed=seed,
            n_samples=n_samples,
        )

    if kind == "rings":
        n_r0, n_r1 = _split_counts(n_samples, 2)
        t0 = rng.uniform(0.0, 2.0 * np.pi, size=n_r0)
        t1 = rng.uniform(0.0, 2.0 * np.pi, size=n_r1)
        ring0 = np.column_stack(
            [-1.0 + 1.8 * np.cos(t0), 1.8 * np.sin(t0), np.zeros(n_r0)]
        )
        ring1 = np.column_stack(
            [1.0 + 1.8 * np.cos(t1), np.zeros(n_r1), 1.8 * np.sin(t1)]
        )
        points = np.vstack([ring0, ring1]) + rng.normal(
            0.0, 0.12, size=(n_samples, 3)
        )
        labels = np.concatenate(
            [
                np.zeros(n_r0, dtype=np.int64),
                np.ones(n_r1, dtype=np.int64),
            ]
        )
        points, labels = _shuffle(rng, points, labels)
        return Dataset(
            points=points,
            labels=labels,
            name="rings",
            dim=3,
            seed=seed,
            n_samples=n_samples,
        )

    if kind == "helix":
        n_s0, n_s1 = _split_counts(n_samples, 2)
        t0 = rng.uniform(0.0, 4.0 * np.pi, size=n_s0)
        t1 = rng.uniform(0.0, 4.0 * np.pi, size=n_s1)
        strand0 = np.column_stack([2.0 * np.cos(t0), 2.0 * np.sin(t0), 0.7 * t0])
        strand1 = np.column_stack(
            [2.0 * np.cos(t1 + np.pi), 2.0 * np.sin(t1 + np.pi), 0.7 * t1]
        )
        points = np.vstack([strand0, strand1]) + rng.normal(
            0.0, 0.16, size=(n_samples, 3)
        )
        labels = np.concatenate(
            [
                np.zeros(n_s0, dtype=np.int64),
                np.ones(n_s1, dtype=np.int64),
            ]
        )
        points, labels = _shuffle(rng, points, labels)
        return Dataset(
            points=points,
            labels=labels,
            name="helix",
            dim=3,
            seed=seed,
            n_samples=n_samples,
        )

    raise ValueError(f"Unsupported 3D dataset kind: {kind!r}")


def generate_dataset(dim: int, kind: str, n_samples: int, seed: int = 42) -> Dataset:
    """Dispatch helper for 2D or 3D synthetic datasets."""
    if dim == 2:
        return generate_2d(kind, n_samples, seed=seed)  # type: ignore[arg-type]
    if dim == 3:
        return generate_3d(kind, n_samples, seed=seed)  # type: ignore[arg-type]
    raise ValueError(f"dim must be 2 or 3, got {dim!r}")
