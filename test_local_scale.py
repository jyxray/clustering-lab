"""Unit tests for the local k-NN scale-invariant clustering upgrade."""

import unittest

import numpy as np

from algo_radius_variance import (
    local_scale_distance_matrix,
    local_scale_variance_cluster,
)
from benchmarks_classic import (
    adjusted_rand_index,
    generate_classic_2d,
    sweep_local_scale_best,
)
from datasets import generate_2d


class TestLocalScaleClustering(unittest.TestCase):
    def test_exact_scale_invariance(self) -> None:
        ds = generate_classic_2d("vary_density", seed=42)
        base_d, base_s = local_scale_distance_matrix(ds.points, k_neighbors=5)
        base_res = local_scale_variance_cluster(
            ds.points, k_neighbors=5, tau_init=0.05, tau_step=0.05, tau_max=1.10
        )

        for factor in (7.5, 0.02):
            scaled = ds.points * factor
            sc_d, sc_s = local_scale_distance_matrix(scaled, k_neighbors=5)
            sc_res = local_scale_variance_cluster(
                scaled, k_neighbors=5, tau_init=0.05, tau_step=0.05, tau_max=1.10
            )
            np.testing.assert_allclose(sc_s, base_s * factor, rtol=1e-11, atol=1e-12)
            # Finite entries match identically after normalization
            finite = np.isfinite(base_d)
            np.testing.assert_allclose(sc_d[finite], base_d[finite], rtol=1e-11, atol=1e-12)
            self.assertTrue(np.array_equal(sc_res.labels, base_res.labels))

    def test_distance_matrix_not_mutated(self) -> None:
        ds = generate_2d("blobs", 100, seed=42)
        rel_d, _ = local_scale_distance_matrix(ds.points, k_neighbors=5)
        snapshot = rel_d.copy()
        from algo_radius_variance import radius_variance_cluster

        _ = radius_variance_cluster(
            ds.points, r_init=0.1, r_step=0.1, r_max=1.2, distance_matrix=rel_d
        )
        self.assertTrue(np.array_equal(rel_d, snapshot))

    def test_vary_density_breakthrough(self) -> None:
        ds = generate_classic_2d("vary_density", seed=42)
        sw = sweep_local_scale_best(ds, k_neighbors=5)
        self.assertGreater(sw.best_full_ari, 0.95)

    def test_circles_100_breakthrough(self) -> None:
        ds = generate_2d("circles", 100, seed=42)
        res = local_scale_variance_cluster(
            ds.points, k_neighbors=5, tau_init=0.05, tau_step=0.05, tau_max=1.11
        )
        self.assertEqual(res.n_clusters, 2)
        self.assertAlmostEqual(adjusted_rand_index(ds.labels, res.labels), 1.0, places=12)

    def test_blobs_100_preserved(self) -> None:
        ds = generate_2d("blobs", 100, seed=42)
        sw = sweep_local_scale_best(ds, k_neighbors=5)
        self.assertAlmostEqual(sw.best_full_ari, 1.0, places=12)
        self.assertEqual(sw.best_k, 4)


if __name__ == "__main__":
    unittest.main()
