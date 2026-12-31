"""Unit tests for the unified, scale-invariant, auto-selecting V4 clustering engine."""

import unittest

import numpy as np

from algo_v4_unified import cluster_v4
from benchmarks_classic import adjusted_rand_index, generate_classic_2d
from datasets import generate_2d, generate_3d


class TestV4Unified(unittest.TestCase):
    def test_exact_scale_invariance_all_views(self) -> None:
        for kind in ("vary_density", "anisotropic"):
            ds = generate_classic_2d(kind, seed=42)  # type: ignore[arg-type]
            base = cluster_v4(ds.points)
            for factor in (9.5, 0.03):
                scaled = cluster_v4(ds.points * factor)
                self.assertEqual(scaled.recommended_view, base.recommended_view)
                self.assertAlmostEqual(scaled.med_aspect, base.med_aspect, places=9)
                self.assertAlmostEqual(scaled.hopkins, base.hopkins, places=9)
                self.assertTrue(np.array_equal(scaled.result.labels, base.result.labels))
                for vk in ("isotropic", "tangent", "vb_meanshift"):
                    self.assertTrue(
                        np.array_equal(scaled.views[vk].labels, base.views[vk].labels),
                        f"Scale invariance failed on {kind} view={vk} factor={factor}",
                    )

    def test_honest_rejection_2d_and_3d_uniform(self) -> None:
        for n in (100, 1000):
            u2 = generate_2d("uniform", n, seed=42)
            r2 = cluster_v4(u2.points)
            self.assertEqual(r2.recommended_view, "refused")
            self.assertTrue(r2.result.refused)

            u3 = generate_3d("uniform", n, seed=42)
            r3 = cluster_v4(u3.points)
            self.assertEqual(r3.recommended_view, "refused")
            self.assertTrue(r3.result.refused)

    def test_single_call_auto_v4_2d_100(self) -> None:
        blobs = generate_2d("blobs", 100, seed=42)
        rb = cluster_v4(blobs.points)
        self.assertEqual(rb.result.n_clusters, 4)
        self.assertGreater(adjusted_rand_index(blobs.labels, rb.result.labels), 0.95)

        moons = generate_2d("moons", 100, seed=42)
        rm = cluster_v4(moons.points)
        self.assertEqual(rm.result.n_clusters, 2)
        self.assertGreater(adjusted_rand_index(moons.labels, rm.result.labels), 0.95)

        circles = generate_2d("circles", 100, seed=42)
        rc = cluster_v4(circles.points)
        self.assertEqual(rc.recommended_view, "tangent")
        self.assertEqual(rc.result.n_clusters, 2)
        self.assertAlmostEqual(adjusted_rand_index(circles.labels, rc.result.labels), 1.0, places=12)

        vd = generate_classic_2d("vary_density", seed=42)
        rvd = cluster_v4(vd.points)
        self.assertEqual(rvd.result.n_clusters, 3)
        self.assertGreater(adjusted_rand_index(vd.labels, rvd.result.labels), 0.95)

        br = generate_classic_2d("bridge", seed=42)
        rbr = cluster_v4(br.points)
        self.assertEqual(rbr.result.n_clusters, 2)
        self.assertGreater(adjusted_rand_index(br.labels, rbr.result.labels), 0.85)

        bn = generate_classic_2d("bg_noise", seed=42)
        rbn = cluster_v4(bn.points)
        self.assertEqual(rbn.result.n_clusters, 3)
        self.assertGreater(adjusted_rand_index(bn.labels, rbn.result.labels), 0.85)

        ov = generate_classic_2d("overlap", seed=42)
        rov = cluster_v4(ov.points)
        self.assertEqual(rov.recommended_view, "vb_meanshift")
        self.assertEqual(rov.result.n_clusters, 3)
        self.assertGreater(adjusted_rand_index(ov.labels, rov.result.labels), 0.50)

        aniso = generate_classic_2d("anisotropic", seed=42)
        ra = cluster_v4(aniso.points)
        self.assertEqual(ra.recommended_view, "tangent")
        self.assertGreater(adjusted_rand_index(aniso.labels, ra.result.labels), 0.65)

    def test_single_call_auto_v4_clean_sweep_1000(self) -> None:
        for dim, kinds, gen in [
            (2, ("blobs", "moons", "circles"), generate_2d),
            (3, ("blobs", "rings", "helix"), generate_3d),
        ]:
            for kind in kinds:
                ds = gen(kind, 1000, seed=42)  # type: ignore[arg-type]
                res = cluster_v4(ds.points)
                self.assertFalse(res.result.refused, f"{dim}D {kind} unexpectedly refused")
                self.assertAlmostEqual(
                    adjusted_rand_index(ds.labels, res.result.labels),
                    1.0,
                    places=12,
                    msg=f"Expected ARI=1.0 on {dim}D {kind} N=1000",
                )


if __name__ == "__main__":
    unittest.main()
