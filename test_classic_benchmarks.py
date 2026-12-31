"""Unit tests for classic 100-point benchmarks, ARI, and known algorithm weaknesses."""

import unittest

import numpy as np

from benchmarks_classic import (
    CLASSIC_KINDS,
    adjusted_rand_index,
    generate_classic_2d,
    sweep_oracle_best,
)


class TestClassicBenchmarks(unittest.TestCase):
    def test_classic_datasets_shape_finite_deterministic(self) -> None:
        for kind in CLASSIC_KINDS:
            a = generate_classic_2d(kind, seed=42)
            b = generate_classic_2d(kind, seed=42)
            self.assertEqual(a.points.shape, (100, 2))
            self.assertEqual(a.labels.shape, (100,))
            self.assertTrue(np.all(np.isfinite(a.points)))
            self.assertTrue(np.array_equal(a.points, b.points))
            self.assertTrue(np.array_equal(a.labels, b.labels))

    def test_adjusted_rand_index(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        self.assertAlmostEqual(adjusted_rand_index(y, y), 1.0, places=12)
        # Arbitrary cluster ID permutation gives 1.0
        perm = np.array([5, 5, 5, 9, 9, 9, -1, -1])
        self.assertAlmostEqual(adjusted_rand_index(y, perm), 1.0, places=12)
        # Constant single cluster against multi-class ground truth gives 0.0
        ones = np.zeros_like(y)
        self.assertAlmostEqual(adjusted_rand_index(y, ones), 0.0, places=12)
        # Hand-calculated exact example: 12 / 37
        yt = np.array([0, 0, 0, 1, 1, 1])
        yp = np.array([0, 0, 1, 1, 1, 1])
        self.assertAlmostEqual(adjusted_rand_index(yt, yp), 12.0 / 37.0, places=12)

    def test_stress_test_failure_signatures(self) -> None:
        results = {k: sweep_oracle_best(generate_classic_2d(k, seed=42)) for k in CLASSIC_KINDS}

        self.assertLess(results["overlap"].best_full_ari, 0.50)
        self.assertLess(results["anisotropic"].best_full_ari, 0.55)
        self.assertGreater(results["anisotropic"].best_k, 3)
        self.assertLess(results["spirals"].best_full_ari, 0.30)

        self.assertLess(results["bg_noise"].best_full_ari, 0.85)
        self.assertGreater(results["bg_noise"].best_k, 3)

        self.assertLess(results["vary_density"].best_full_ari, 0.85)
        self.assertGreater(results["vary_density"].best_k, 3)

        # Bridge cliff collapse: ARI drops below 0.05 within r <= best_radius + 0.15
        br = results["bridge"]
        near_after = (br.radii > br.best_radius) & (br.radii <= br.best_radius + 0.15)
        self.assertTrue(np.any(near_after), "Expected sweep points right after bridge peak")
        self.assertLess(float(br.full_aris[near_after].min()), 0.05)


if __name__ == "__main__":
    unittest.main()
