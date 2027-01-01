"""Unit tests for V6 unified self-tuning spectral clustering engine."""

import unittest

import numpy as np

from algo_v6_spectral import cluster_v6
from benchmarks_classic import adjusted_rand_index, generate_classic_2d
from datasets import generate_2d, generate_3d


class TestV6Spectral(unittest.TestCase):
    def test_exact_scale_and_rotation_invariance(self) -> None:
        th = np.deg2rad(37.0)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float64)
        for kind in ("vary_density", "anisotropic", "overlap"):
            ds = generate_classic_2d(kind, seed=42)  # type: ignore[arg-type]
            base = cluster_v6(ds.points)
            transformed = (ds.points @ rot.T) * 100.0 + np.array([-500.0, 300.0])
            res = cluster_v6(transformed)
            self.assertEqual(res.mode, base.mode, msg=f"mode mismatch on {kind}")
            self.assertAlmostEqual(
                adjusted_rand_index(base.labels, res.labels),
                1.0,
                places=12,
                msg=f"invariance ARI mismatch on {kind}",
            )

    def test_honest_rejection_uniform(self) -> None:
        for n in (100, 1000):
            r2 = cluster_v6(generate_2d("uniform", n, seed=42).points)
            r3 = cluster_v6(generate_3d("uniform", n, seed=42).points)
            self.assertTrue(r2.refused)
            self.assertEqual(r2.mode, "refused")
            self.assertTrue(r3.refused)
            self.assertEqual(r3.mode, "refused")

    def test_seed_42_benchmarks(self) -> None:
        for ds, min_ari in [
            (generate_2d("blobs", 100, seed=42), 0.90),
            (generate_2d("moons", 100, seed=42), 0.90),
            (generate_2d("circles", 100, seed=42), 0.90),
            (generate_classic_2d("vary_density", seed=42), 0.90),
            (generate_classic_2d("anisotropic", seed=42), 0.90),
            (generate_classic_2d("bridge", seed=42), 0.85),
            (generate_classic_2d("overlap", seed=42), 0.65),
            (generate_classic_2d("bg_noise", seed=42), 0.65),
        ]:
            r = cluster_v6(ds.points)
            self.assertFalse(r.refused, msg=f"unexpected refusal on {ds.name}")
            self.assertGreater(
                adjusted_rand_index(ds.labels, r.labels),
                min_ari,
                msg=f"V6 ARI too low on {ds.name}",
            )

    def test_n1000_2d_and_3d_sweep(self) -> None:
        for dim, kinds, gen in [
            (2, ("blobs", "moons", "circles"), generate_2d),
            (3, ("blobs", "rings", "helix"), generate_3d),
        ]:
            for kind in kinds:
                ds = gen(kind, 1000, seed=42)  # type: ignore[arg-type]
                res = cluster_v6(ds.points)
                self.assertGreaterEqual(
                    adjusted_rand_index(ds.labels, res.labels),
                    0.99,
                    msg=f"{dim}D {kind} N=1000 expected ARI>=0.99",
                )
                self.assertLess(
                    res.runtime_ms,
                    1200.0,
                    msg=f"{dim}D {kind} N=1000 took {res.runtime_ms:.1f}ms (expected <1200ms)",
                )


if __name__ == "__main__":
    unittest.main()
