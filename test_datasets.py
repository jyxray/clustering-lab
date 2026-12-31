"""Unit tests verifying determinism, shapes, and RNG isolation of datasets.py."""

import unittest

import numpy as np

from datasets import (
    KINDS_2D,
    KINDS_3D,
    dataset_checksum,
    generate_2d,
    generate_3d,
    generate_dataset,
)


class TestDatasets(unittest.TestCase):
    def test_shapes_and_finite_values(self) -> None:
        for n in (100, 1000):
            for kind in KINDS_2D:
                ds = generate_2d(kind, n, seed=42)
                self.assertEqual(ds.points.shape, (n, 2))
                self.assertEqual(ds.labels.shape, (n,))
                self.assertTrue(np.all(np.isfinite(ds.points)))
                self.assertEqual(ds.dim, 2)
                self.assertEqual(ds.n_samples, n)
                self.assertEqual(ds.seed, 42)

            for kind in KINDS_3D:
                ds = generate_3d(kind, n, seed=42)
                self.assertEqual(ds.points.shape, (n, 3))
                self.assertEqual(ds.labels.shape, (n,))
                self.assertTrue(np.all(np.isfinite(ds.points)))
                self.assertEqual(ds.dim, 3)
                self.assertEqual(ds.n_samples, n)
                self.assertEqual(ds.seed, 42)

    def test_same_seed_bitwise_identical(self) -> None:
        for kind in KINDS_2D:
            a = generate_dataset(2, kind, 100, seed=42)
            b = generate_dataset(2, kind, 100, seed=42)
            self.assertTrue(np.array_equal(a.points, b.points))
            self.assertTrue(np.array_equal(a.labels, b.labels))
            self.assertEqual(dataset_checksum(a.points), dataset_checksum(b.points))

        for kind in KINDS_3D:
            a = generate_dataset(3, kind, 1000, seed=42)
            b = generate_dataset(3, kind, 1000, seed=42)
            self.assertTrue(np.array_equal(a.points, b.points))
            self.assertTrue(np.array_equal(a.labels, b.labels))
            self.assertEqual(dataset_checksum(a.points), dataset_checksum(b.points))

    def test_different_seeds_produce_different_points(self) -> None:
        for kind in KINDS_2D:
            a = generate_2d(kind, 100, seed=42)
            b = generate_2d(kind, 100, seed=2027)
            self.assertFalse(np.array_equal(a.points, b.points))
            self.assertNotEqual(dataset_checksum(a.points), dataset_checksum(b.points))

        for kind in KINDS_3D:
            a = generate_3d(kind, 100, seed=42)
            b = generate_3d(kind, 100, seed=2027)
            self.assertFalse(np.array_equal(a.points, b.points))
            self.assertNotEqual(dataset_checksum(a.points), dataset_checksum(b.points))

    def test_does_not_mutate_global_numpy_rng(self) -> None:
        np.random.seed(12345)
        expected_state = np.random.get_state()
        expected_draw = np.random.random(5)

        np.random.set_state(expected_state)
        _ = generate_2d("blobs", 100, seed=42)
        _ = generate_3d("rings", 100, seed=42)
        actual_draw = np.random.random(5)

        self.assertTrue(np.array_equal(expected_draw, actual_draw))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            generate_dataset(4, "blobs", 100, seed=42)
        with self.assertRaises(ValueError):
            generate_2d("unknown", 100, seed=42)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generate_3d("unknown", 100, seed=42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
