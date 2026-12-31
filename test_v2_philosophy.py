"""Unit tests for the zero-tuning V2 philosophy clustering algorithm."""

import unittest

import numpy as np

from algo_v2_philosophy import cluster_v2
from benchmarks_classic import adjusted_rand_index, generate_classic_2d
from datasets import generate_2d


class TestV2Philosophy(unittest.TestCase):
    def test_exact_scale_invariance(self) -> None:
        ds = generate_classic_2d("vary_density", seed=42)
        base = cluster_v2(ds.points)

        for factor in (12.3, 0.05):
            scaled = cluster_v2(ds.points * factor)
            self.assertAlmostEqual(scaled.hopkins, base.hopkins, places=9)
            self.assertEqual(scaled.refused, base.refused)
            self.assertTrue(np.array_equal(scaled.core_mask, base.core_mask))
            self.assertTrue(np.array_equal(scaled.labels, base.labels))

    def test_honest_rejection_on_uniform(self) -> None:
        for n in (100, 1000):
            ds = generate_2d("uniform", n, seed=42)
            res = cluster_v2(ds.points)
            self.assertTrue(res.refused)
            self.assertEqual(res.n_clusters, 0)
            self.assertEqual(res.n_noise, n)
            self.assertGreaterEqual(res.hopkins, 0.40)
            self.assertLessEqual(res.hopkins, 0.58)

    def test_fixed_default_params_zero_tuning_benchmarks(self) -> None:
        blobs = generate_2d("blobs", 100, seed=42)
        r_b = cluster_v2(blobs.points)
        self.assertFalse(r_b.refused)
        self.assertEqual(r_b.n_clusters, 4)
        self.assertGreater(adjusted_rand_index(blobs.labels, r_b.labels), 0.95)

        moons = generate_2d("moons", 100, seed=42)
        r_m = cluster_v2(moons.points)
        self.assertFalse(r_m.refused)
        self.assertEqual(r_m.n_clusters, 2)
        self.assertGreater(adjusted_rand_index(moons.labels, r_m.labels), 0.95)

        vd = generate_classic_2d("vary_density", seed=42)
        r_vd = cluster_v2(vd.points)
        self.assertFalse(r_vd.refused)
        self.assertEqual(r_vd.n_clusters, 3)
        self.assertGreater(adjusted_rand_index(vd.labels, r_vd.labels), 0.95)

        br = generate_classic_2d("bridge", seed=42)
        r_br = cluster_v2(br.points)
        self.assertFalse(r_br.refused)
        self.assertEqual(r_br.n_clusters, 2)
        self.assertGreater(adjusted_rand_index(br.labels, r_br.labels), 0.85)

        bn = generate_classic_2d("bg_noise", seed=42)
        r_bn = cluster_v2(bn.points)
        self.assertFalse(r_bn.refused)
        self.assertEqual(r_bn.n_clusters, 3)
        self.assertGreaterEqual(r_bn.n_noise, 15)
        self.assertGreater(adjusted_rand_index(bn.labels, r_bn.labels), 0.85)


if __name__ == "__main__":
    unittest.main()
