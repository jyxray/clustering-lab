"""Unit tests verifying math identities, stopping modes, and benchmark behavior."""

import unittest

import numpy as np

from algo_radius_variance import (
    brute_force_dispersion_score,
    cluster_purity,
    merged_dispersion_score,
    radius_variance_cluster,
)
from datasets import generate_2d


class TestRadiusVarianceClustering(unittest.TestCase):
    def test_merged_score_matches_brute_force(self) -> None:
        rng = np.random.default_rng(7)
        for mode in ("sum_sq_div_n", "mean_pair_sq"):
            for _ in range(10):
                n_a = int(rng.integers(1, 25))
                n_b = int(rng.integers(1, 25))
                a = rng.normal(loc=1.5, scale=2.0, size=(n_a, 2))
                b = rng.normal(loc=-2.0, scale=1.2, size=(n_b, 2))
                merged = np.vstack([a, b])

                expected = brute_force_dispersion_score(merged, score_mode=mode)  # type: ignore[arg-type]
                got = merged_dispersion_score(
                    len(a),
                    a.sum(axis=0),
                    float(np.sum(a * a)),
                    len(b),
                    b.sum(axis=0),
                    float(np.sum(b * b)),
                    score_mode=mode,  # type: ignore[arg-type]
                )
                self.assertAlmostEqual(got, expected, places=9)

    def test_stop_after_first_radius_stops_early(self) -> None:
        ds = generate_2d("blobs", 100, seed=42)
        span = float(np.ptp(ds.points, axis=0).max())
        res = radius_variance_cluster(
            ds.points,
            r_init=0.005 * span,
            r_step=0.005 * span,
            stop_after_first_radius=True,
        )
        self.assertGreater(res.n_clusters, 1)
        self.assertLess(res.n_clusters, 100)
        self.assertEqual(res.history[-1].merges, 0)

    def test_unbounded_radius_converges_to_one_cluster(self) -> None:
        ds = generate_2d("blobs", 100, seed=42)
        res = radius_variance_cluster(ds.points, r_init=0.1, r_step=0.2, r_max=None, record_labels=False)
        self.assertEqual(res.n_clusters, 1)

    def test_benchmarks_on_seed_42(self) -> None:
        blobs = generate_2d("blobs", 100, seed=42)
        res_b = radius_variance_cluster(blobs.points, r_init=0.08, r_step=0.08, r_max=1.80)
        self.assertEqual(res_b.n_clusters, 4)
        self.assertAlmostEqual(cluster_purity(res_b.labels, blobs.labels), 1.0)

        moons = generate_2d("moons", 100, seed=42)
        res_m = radius_variance_cluster(moons.points, r_init=0.02, r_step=0.02, r_max=0.28)
        self.assertEqual(res_m.n_clusters, 3)
        self.assertAlmostEqual(cluster_purity(res_m.labels, moons.labels), 1.0)

        moons_1k = generate_2d("moons", 1000, seed=42)
        res_m1k = radius_variance_cluster(moons_1k.points, r_init=0.02, r_step=0.02, r_max=0.20, record_labels=False)
        self.assertEqual(res_m1k.n_clusters, 2)
        self.assertAlmostEqual(cluster_purity(res_m1k.labels, moons_1k.labels), 1.0)

        circles = generate_2d("circles", 1000, seed=42)
        res_c = radius_variance_cluster(circles.points, r_init=0.05, r_step=0.05, r_max=0.65, record_labels=False)
        self.assertEqual(res_c.n_clusters, 2)
        self.assertAlmostEqual(cluster_purity(res_c.labels, circles.labels), 1.0)

    def test_score_modes_produce_identical_final_partition(self) -> None:
        cases = [
            ("blobs", 100, 0.08, 0.08, 1.80),
            ("moons", 100, 0.02, 0.02, 0.28),
        ]
        for kind, n, r_init, r_step, r_max in cases:
            ds = generate_2d(kind, n, seed=42)  # type: ignore[arg-type]
            r1 = radius_variance_cluster(ds.points, r_init, r_step, r_max=r_max, score_mode="sum_sq_div_n")
            r2 = radius_variance_cluster(ds.points, r_init, r_step, r_max=r_max, score_mode="mean_pair_sq")
            self.assertTrue(np.array_equal(r1.labels, r2.labels))


if __name__ == "__main__":
    unittest.main()
