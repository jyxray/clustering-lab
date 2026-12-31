"""Unit tests for the V3 multi-perspective clustering suite (2D & 3D)."""

import unittest

import numpy as np

from algo_v3_suite import (
    cluster_v3_peaks,
    cluster_v3_suite,
    cluster_v3_tangent,
    local_tangent_distance_matrix,
)
from benchmarks_classic import adjusted_rand_index, generate_classic_2d
from datasets import generate_2d, generate_3d


class TestV3Suite(unittest.TestCase):
    def test_tangent_exact_scale_invariance(self) -> None:
        ds = generate_classic_2d("anisotropic", seed=42)
        d0, _, g0 = local_tangent_distance_matrix(ds.points, k_dir=5, beta=4.0)
        r0 = cluster_v3_tangent(ds.points)

        for factor in (6.5, 0.08):
            df, _, gf = local_tangent_distance_matrix(ds.points * factor, k_dir=5, beta=4.0)
            rf = cluster_v3_tangent(ds.points * factor)
            np.testing.assert_allclose(df, d0 * factor, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(gf, g0, rtol=1e-10, atol=1e-12)
            self.assertTrue(np.array_equal(rf.labels, r0.labels))

    def test_2d_breakthroughs(self) -> None:
        aniso = generate_classic_2d("anisotropic", seed=42)
        res_a = cluster_v3_tangent(aniso.points)
        self.assertFalse(res_a.refused)
        self.assertGreater(adjusted_rand_index(aniso.labels, res_a.labels), 0.65)

        ov = generate_classic_2d("overlap", seed=42)
        res_o = cluster_v3_peaks(ov.points)
        self.assertFalse(res_o.refused)
        self.assertGreaterEqual(res_o.n_clusters, 2)
        self.assertGreater(adjusted_rand_index(ov.labels, res_o.labels), 0.40)

        br = generate_classic_2d("bridge", seed=42)
        res_b = cluster_v3_peaks(br.points)
        self.assertFalse(res_b.refused)
        self.assertEqual(res_b.n_clusters, 2)
        self.assertGreater(adjusted_rand_index(br.labels, res_b.labels), 0.85)

        uni = generate_2d("uniform", 100, seed=42)
        suite = cluster_v3_suite(uni.points)
        for view_name, res in suite.items():
            self.assertTrue(res.refused, f"Expected refusal on uniform for view {view_name}")

    def test_3d_breakthroughs(self) -> None:
        for n in (100, 1000):
            u3 = generate_3d("uniform", n, seed=42)
            ru = cluster_v3_tangent(u3.points)
            self.assertTrue(ru.refused)

        b100 = generate_3d("blobs", 100, seed=42)
        rb100 = cluster_v3_tangent(b100.points)
        self.assertEqual(rb100.n_clusters, 4)
        self.assertAlmostEqual(adjusted_rand_index(b100.labels, rb100.labels), 1.0, places=12)

        b1000 = generate_3d("blobs", 1000, seed=42)
        rb1000 = cluster_v3_tangent(b1000.points)
        self.assertEqual(rb1000.n_clusters, 4)
        self.assertAlmostEqual(adjusted_rand_index(b1000.labels, rb1000.labels), 1.0, places=12)

        r1000 = generate_3d("rings", 1000, seed=42)
        rr1000 = cluster_v3_tangent(r1000.points)
        self.assertEqual(rr1000.n_clusters, 2)
        self.assertAlmostEqual(adjusted_rand_index(r1000.labels, rr1000.labels), 1.0, places=12)

        h1000 = generate_3d("helix", 1000, seed=42)
        rh1000 = cluster_v3_tangent(h1000.points)
        self.assertEqual(rh1000.n_clusters, 2)
        self.assertAlmostEqual(adjusted_rand_index(h1000.labels, rh1000.labels), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
