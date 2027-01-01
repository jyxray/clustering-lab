"""Unit tests for the deep visual CNN clustering pipeline (rasterizer, model, loss, benchmarks)."""

import unittest

import numpy as np
import torch

from algo_cnn_visual import (
    DEFAULT_MODEL_PATH,
    VisualClusterUNet,
    cluster_cnn_visual,
    discriminative_instance_loss,
)
from benchmarks_classic import adjusted_rand_index, generate_classic_2d
from cnn_synth_data import points_to_visual_tensor
from datasets import generate_2d


class TestCNNVisualClustering(unittest.TestCase):
    def test_rasterizer_translation_and_scale_invariance(self) -> None:
        ds = generate_classic_2d("vary_density", seed=42)
        img0, xy0 = points_to_visual_tensor(ds.points, grid_size=64)
        self.assertEqual(img0.shape, (5, 64, 64))
        self.assertEqual(xy0.shape, (100, 2))
        self.assertTrue(np.all(np.isfinite(img0)))

        transformed = ds.points * 7.3 + np.array([50.0, -30.0])
        img1, xy1 = points_to_visual_tensor(transformed, grid_size=64)
        np.testing.assert_allclose(img1, img0, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(xy1, xy0, rtol=1e-4, atol=1e-5)

    def test_unet_forward_and_loss_gradients(self) -> None:
        model = VisualClusterUNet(in_channels=5, emb_dim=8, base_ch=16)
        x = torch.randn(2, 5, 64, 64)
        emb_map, valid_map, cl_logit, e1, e2 = model(x, return_features=True)
        self.assertEqual(emb_map.shape, (2, 8, 64, 64))
        self.assertEqual(valid_map.shape, (2, 1, 64, 64))
        self.assertEqual(cl_logit.shape, (2,))
        self.assertEqual(e1.shape, (2, 16, 64, 64))
        self.assertEqual(e2.shape, (2, 32, 32, 32))

        pt_embs = emb_map[0, :, :20, 0].T.contiguous()
        labels = torch.tensor([0] * 8 + [1] * 8 + [-1] * 4, dtype=torch.long)
        loss = discriminative_instance_loss(pt_embs, labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        grad_norm = sum(
            float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None
        )
        self.assertGreater(grad_norm, 0.0)

    def test_trained_checkpoint_benchmarks(self) -> None:
        if not DEFAULT_MODEL_PATH.exists():
            self.skipTest("Trained CNN checkpoint not found yet")

        uni = generate_2d("uniform", 100, seed=42)
        ru = cluster_cnn_visual(uni.points, model_path=DEFAULT_MODEL_PATH)
        self.assertTrue(ru.refused)
        self.assertLess(ru.clusterable_prob, 0.50)

        for ds, min_ari in [
            (generate_2d("blobs", 100, seed=42), 0.85),
            (generate_2d("moons", 100, seed=42), 0.85),
            (generate_2d("circles", 100, seed=42), 0.85),
            (generate_classic_2d("anisotropic", seed=42), 0.80),
        ]:
            rc = cluster_cnn_visual(ds.points, model_path=DEFAULT_MODEL_PATH)
            self.assertFalse(rc.refused, f"Unexpected refusal on {ds.name}")
            self.assertGreater(
                adjusted_rand_index(ds.labels, rc.labels),
                min_ari,
                msg=f"CNN ARI too low on {ds.name}",
            )

        spirals = generate_classic_2d("spirals", seed=42)
        rs = cluster_cnn_visual(spirals.points, model_path=DEFAULT_MODEL_PATH)
        self.assertFalse(rs.refused, "Expected Visual CNN to recognize held-out 2D spirals")
        self.assertGreater(adjusted_rand_index(spirals.labels, rs.labels), 0.65)

        overlap = generate_classic_2d("overlap", seed=42)
        ro = cluster_cnn_visual(overlap.points, model_path=DEFAULT_MODEL_PATH)
        self.assertFalse(ro.refused, "Expected Visual CNN to recognize held-out 2D overlap")
        self.assertGreater(adjusted_rand_index(overlap.labels, ro.labels), 0.45)

        blobs_1k = generate_2d("blobs", 1000, seed=42)
        _ = cluster_cnn_visual(blobs_1k.points, model_path=DEFAULT_MODEL_PATH)  # warm up CUDA cache
        rb1k = cluster_cnn_visual(blobs_1k.points, model_path=DEFAULT_MODEL_PATH)
        self.assertGreater(adjusted_rand_index(blobs_1k.labels, rb1k.labels), 0.90)
        self.assertLess(
            rb1k.runtime_ms,
            200.0,
            msg=f"Expected GPU Mean-Shift < 200ms on N=1000, got {rb1k.runtime_ms:.1f}ms",
        )


if __name__ == "__main__":
    unittest.main()
