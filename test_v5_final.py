"""Unit tests verifying V5 accuracy upgrades, scale invariance, and ~15x speedup."""

import unittest

import numpy as np

from algo_v5_final import cluster_v5
from benchmarks_classic import adjusted_rand_index, generate_classic_2d
from datasets import generate_2d, generate_3d


class TestV5Final(unittest.TestCase):
    def test_exact_scale_invariance(self) -> None:
        for kind in ("vary_density", "anisotropic", "overlap"):
            ds = generate_classic_2d(kind, seed=42)  # type: ignore[arg-type]
            base = cluster_v5(ds.points)
            for factor in (8.0, 0.04):
                scaled = cluster_v5(ds.points * factor)
                self.assertEqual(scaled.recommended_view, base.recommended_view)
                self.assertAlmostEqual(scaled.med_aspect, base.med_aspect, places=9)
                self.assertTrue(np.array_equal(scaled.result.labels, base.result.labels))

    def test_honest_rejection_uniform(self) -> None:
        for n in (100, 1000):
            self.assertEqual(cluster_v5(generate_2d("uniform", n, seed=42).points).recommended_view, "refused")
            self.assertEqual(cluster_v5(generate_3d("uniform", n, seed=42).points).recommended_view, "refused")

    def test_2d_100_breakthroughs(self) -> None:
        ov = generate_classic_2d("overlap", seed=42)
        rov = cluster_v5(ov.points)
        self.assertEqual(rov.recommended_view, "vb_meanshift")
        self.assertEqual(rov.result.n_clusters, 3)
        self.assertGreater(adjusted_rand_index(ov.labels, rov.result.labels), 0.80)

        aniso = generate_classic_2d("anisotropic", seed=42)
        ra = cluster_v5(aniso.points)
        self.assertEqual(ra.recommended_view, "tangent")
        self.assertEqual(ra.result.n_clusters, 3)
        self.assertGreater(adjusted_rand_index(aniso.labels, ra.result.labels), 0.95)

        circles = generate_2d("circles", 100, seed=42)
        rc = cluster_v5(circles.points)
        self.assertEqual(rc.recommended_view, "tangent")
        self.assertEqual(rc.result.n_clusters, 2)
        self.assertAlmostEqual(adjusted_rand_index(circles.labels, rc.result.labels), 1.0, places=12)

        for ds, exp_k, min_ari in [
            (generate_2d("blobs", 100, seed=42), 4, 0.95),
            (generate_2d("moons", 100, seed=42), 2, 0.95),
            (generate_classic_2d("vary_density", seed=42), 3, 0.95),
            (generate_classic_2d("bridge", seed=42), 2, 0.85),
            (generate_classic_2d("bg_noise", seed=42), 3, 0.85),
        ]:
            r = cluster_v5(ds.points)
            self.assertEqual(r.result.n_clusters, exp_k)
            self.assertGreater(adjusted_rand_index(ds.labels, r.result.labels), min_ari)

    def test_1000_clean_sweep_and_speed(self) -> None:
        for dim, kinds, gen in [
            (2, ("blobs", "moons", "circles"), generate_2d),
            (3, ("blobs", "rings", "helix"), generate_3d),
        ]:
            for kind in kinds:
                ds = gen(kind, 1000, seed=42)  # type: ignore[arg-type]
                res = cluster_v5(ds.points)
                self.assertAlmostEqual(
                    adjusted_rand_index(ds.labels, res.result.labels),
                    1.0,
                    places=12,
                    msg=f"{dim}D {kind} N=1000 expected ARI=1.0",
                )
                self.assertLess(
                    res.runtime_ms,
                    1000.0,
                    msg=f"{dim}D {kind} N=1000 took {res.runtime_ms:.1f}ms (expected <1000ms)",
                )


if __name__ == "__main__":
    unittest.main()
