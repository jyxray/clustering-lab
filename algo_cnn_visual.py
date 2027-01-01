"""Deep Visual CNN Clustering (PyTorch U-Net + discriminative instance embeddings)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cnn_synth_data import GRID_SIZE, points_to_visual_tensor, sample_synthetic_cloud

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "visual_cluster_unet.pt"


def _num_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BottleneckSelfAttention(nn.Module):
    """Global multi-head self-attention at the U-Net bottleneck for long-range arm tracking."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        t_norm = self.norm1(tokens)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens.transpose(1, 2).view(b, c, h, w)


class VisualClusterUNet(nn.Module):
    """Slim U-Net + bottleneck self-attention for dense embeddings, noise mask, and clusterability."""

    def __init__(self, in_channels: int = 5, emb_dim: int = 8, base_ch: int = 24) -> None:
        super().__init__()
        c1, c2, c3, cb = base_ch, base_ch * 2, base_ch * 4, base_ch * 4
        self.enc1 = ConvBlock(in_channels, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.bottleneck = ConvBlock(c3, cb)
        self.bottleneck_attn = BottleneckSelfAttention(cb, num_heads=4)

        self.pool = nn.MaxPool2d(2)

        self.dec3 = ConvBlock(cb + c3, c3)
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)

        self.emb_head = nn.Conv2d(c1, emb_dim, kernel_size=1)
        self.valid_head = nn.Conv2d(c1, 1, kernel_size=1)
        self.clusterable_head = nn.Sequential(
            nn.Linear(cb * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck_attn(self.bottleneck(self.pool(e3)))

        # Global honest-rejection head (avg + max pool over bottleneck)
        b_avg = b.mean(dim=(2, 3))
        b_max = b.amax(dim=(2, 3))
        clusterable_logit = self.clusterable_head(torch.cat([b_avg, b_max], dim=1)).squeeze(-1)

        d3 = self.dec3(
            torch.cat(
                [F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False), e3],
                dim=1,
            )
        )
        d2 = self.dec2(
            torch.cat(
                [F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2],
                dim=1,
            )
        )
        d1 = self.dec1(
            torch.cat(
                [F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1],
                dim=1,
            )
        )

        emb_map = self.emb_head(d1)
        valid_map = self.valid_head(d1)
        if return_features:
            return emb_map, valid_map, clusterable_logit, e1, e2
        return emb_map, valid_map, clusterable_logit


def _sample_at_points(
    feature_map: torch.Tensor,
    norm_xy: torch.Tensor,
) -> torch.Tensor:
    """Sample a (C, H, W) tensor at continuous normalized coordinates (N, 2) in [-1, 1]."""
    grid = norm_xy.view(1, 1, -1, 2)  # (1, 1, N, 2): (x, y)
    sampled = F.grid_sample(
        feature_map.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[0, :, 0, :].T  # (N, C)


def discriminative_instance_loss(
    point_embs: torch.Tensor,
    labels: torch.Tensor,
    delta_v: float = 0.5,
    delta_d: float = 1.5,
) -> torch.Tensor:
    """Pull/push discriminative embedding loss (De Brabandere et al., 2017).

    Ignores noise points (label < 0), which are supervised by the valid-point BCE head.
    """
    valid = labels >= 0
    if int(valid.sum().item()) == 0:
        return point_embs.sum() * 0.0

    embs = point_embs[valid]
    lbls = labels[valid]
    uniq = torch.unique(lbls)
    k = int(uniq.numel())
    if k == 0:
        return point_embs.sum() * 0.0

    centers = []
    pull_terms = []
    for cid in uniq:
        mask = lbls == cid
        c_embs = embs[mask]
        mu = c_embs.mean(dim=0)
        centers.append(mu)
        dists = torch.norm(c_embs - mu.unsqueeze(0), dim=1)
        pull_terms.append(F.relu(dists - delta_v).pow(2).mean())

    l_pull = torch.stack(pull_terms).mean()
    centers_t = torch.stack(centers)  # (K, D)
    l_reg = torch.norm(centers_t, dim=1).mean()

    if k >= 2:
        cdist = torch.cdist(centers_t, centers_t, p=2)
        eye = torch.eye(k, device=cdist.device, dtype=torch.bool)
        pair_d = cdist[~eye]
        l_push = F.relu(2.0 * delta_d - pair_d).pow(2).mean()
    else:
        l_push = embs.sum() * 0.0

    return l_pull + l_push + 0.001 * l_reg


@dataclass(frozen=True)
class CNNClusterResult:
    labels: np.ndarray
    n_clusters: int
    n_noise: int
    clusterable_prob: float
    refused: bool
    point_valid_probs: np.ndarray
    point_embeddings: np.ndarray
    input_image: np.ndarray
    enc1_map: np.ndarray | None
    enc2_map: np.ndarray | None
    emb_map: np.ndarray
    runtime_ms: float


def _load_model(model_path: Path | str, device: torch.device) -> VisualClusterUNet:
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = VisualClusterUNet(
        in_channels=int(cfg.get("in_channels", 5)),
        emb_dim=int(cfg.get("emb_dim", 8)),
        base_ch=int(cfg.get("base_ch", 24)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


_MODEL_CACHE: dict[tuple[str, str], VisualClusterUNet] = {}


def cluster_cnn_visual(
    points: np.ndarray,
    model: VisualClusterUNet | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    ms_bandwidth: float = 0.70,
    merge_radius: float = 1.45,
    noise_thresh: float = 0.45,
    clusterable_thresh: float = 0.50,
    min_cluster_size: int = 5,
    return_features: bool = False,
    device: str | None = None,
) -> CNNClusterResult:
    """Cluster any 2D point cloud using the trained VisualClusterUNet CNN."""
    t0 = time.perf_counter()
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    if model is None:
        key = (str(Path(model_path).resolve()), str(dev))
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = _load_model(model_path, dev)
        model = _MODEL_CACHE[key]
    else:
        dev = next(model.parameters()).device

    img_np, norm_xy_np = points_to_visual_tensor(pts, grid_size=GRID_SIZE)
    x_t = torch.from_numpy(img_np).unsqueeze(0).to(dev)
    xy_t = torch.from_numpy(norm_xy_np).to(dev)

    with torch.no_grad():
        if return_features:
            emb_map_t, valid_map_t, cl_logit_t, e1_t, e2_t = model(x_t, return_features=True)
            enc1_np = e1_t[0].detach().cpu().numpy()
            enc2_np = e2_t[0].detach().cpu().numpy()
        else:
            emb_map_t, valid_map_t, cl_logit_t = model(x_t, return_features=False)
            enc1_np = None
            enc2_np = None

        cl_prob = float(torch.sigmoid(cl_logit_t[0]).item())
        emb_map_np = emb_map_t[0].detach().cpu().numpy()

        if n == 0:
            return CNNClusterResult(
                labels=np.empty(0, dtype=np.int64),
                n_clusters=0,
                n_noise=0,
                clusterable_prob=cl_prob,
                refused=True,
                point_valid_probs=np.empty(0, dtype=np.float32),
                point_embeddings=np.empty((0, emb_map_np.shape[0]), dtype=np.float32),
                input_image=img_np,
                enc1_map=enc1_np,
                enc2_map=enc2_np,
                emb_map=emb_map_np,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        pt_embs_t = _sample_at_points(emb_map_t[0], xy_t)
        pt_valid_logits_t = _sample_at_points(valid_map_t[0], xy_t).squeeze(-1)
        pt_valid_probs_t = torch.sigmoid(pt_valid_logits_t)

        # Honest rejection gate learned by the CNN
        if cl_prob < clusterable_thresh:
            return CNNClusterResult(
                labels=np.full(n, -1, dtype=np.int64),
                n_clusters=0,
                n_noise=n,
                clusterable_prob=cl_prob,
                refused=True,
                point_valid_probs=pt_valid_probs_t.detach().cpu().numpy().astype(np.float32),
                point_embeddings=pt_embs_t.detach().cpu().numpy().astype(np.float32),
                input_image=img_np,
                enc1_map=enc1_np,
                enc2_map=enc2_np,
                emb_map=emb_map_np,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # GPU-accelerated Gaussian Mean-Shift in the learned 8-D embedding space
        valid_mask_t = pt_valid_probs_t >= noise_thresh
        valid_idx_t = torch.nonzero(valid_mask_t, as_tuple=False).squeeze(-1)
        adj_np: np.ndarray | None = None
        if int(valid_idx_t.numel()) >= min_cluster_size:
            ve = pt_embs_t[valid_idx_t]
            modes = ve.clone()
            inv_2bw2 = 0.5 / (ms_bandwidth * ms_bandwidth)
            for _ in range(20):
                d = torch.cdist(modes, ve)
                w = torch.exp(-(d * d) * inv_2bw2)
                modes = (w @ ve) / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            adj_np = (torch.cdist(modes, modes) <= merge_radius).detach().cpu().numpy()

        valid_idx = valid_idx_t.detach().cpu().numpy()
        pt_valid_probs = pt_valid_probs_t.detach().cpu().numpy().astype(np.float32)
        pt_embs = pt_embs_t.detach().cpu().numpy().astype(np.float32)

    labels = np.full(n, -1, dtype=np.int64)
    if adj_np is not None:
        m = len(valid_idx)
        visited = np.zeros(m, dtype=bool)
        comps: list[list[int]] = []
        for i in range(m):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.flatnonzero(adj_np[u] & (~visited)):
                    visited[v] = True
                    stack.append(int(v))
            if len(comp) >= min_cluster_size:
                comps.append([int(valid_idx[idx]) for idx in comp])

        comps.sort(key=lambda idxs: (-len(idxs), min(idxs)))
        for cid, comp in enumerate(comps):
            labels[comp] = cid
        k_found = len(comps)
    else:
        k_found = 0

    return CNNClusterResult(
        labels=labels,
        n_clusters=k_found,
        n_noise=int(np.sum(labels == -1)),
        clusterable_prob=cl_prob,
        refused=(k_found == 0),
        point_valid_probs=pt_valid_probs,
        point_embeddings=pt_embs,
        input_image=img_np,
        enc1_map=enc1_np,
        enc2_map=enc2_np,
        emb_map=emb_map_np,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )


def train_visual_cnn(
    save_path: Path | str = DEFAULT_MODEL_PATH,
    total_steps: int = 2000,
    batch_size: int = 32,
    lr: float = 1.8e-3,
    seed: int = 202701,
) -> Path:
    """Train VisualClusterUNet online on procedurally generated leak-free 2D point clouds."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training VisualClusterUNet on device={device} | steps={total_steps} | batch={batch_size}")

    config = {"in_channels": 5, "emb_dim": 8, "base_ch": 24, "grid_size": GRID_SIZE}
    model = VisualClusterUNet(
        in_channels=config["in_channels"],
        emb_dim=config["emb_dim"],
        base_ch=config["base_ch"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=5e-5)

    loss_history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    running = {"total": 0.0, "inst": 0.0, "valid": 0.0, "cl": 0.0}
    log_every = 200

    model.train()
    for step in range(1, total_steps + 1):
        imgs = np.empty((batch_size, 5, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        xy_list: list[np.ndarray] = []
        lbl_list: list[np.ndarray] = []
        cl_targets = np.empty(batch_size, dtype=np.float32)
        max_n = 0

        for b in range(batch_size):
            pts, lbl, is_cl = sample_synthetic_cloud(rng)
            img, norm_xy = points_to_visual_tensor(pts, grid_size=GRID_SIZE)
            imgs[b] = img
            xy_list.append(norm_xy)
            lbl_list.append(lbl)
            cl_targets[b] = float(is_cl)
            if len(norm_xy) > max_n:
                max_n = len(norm_xy)

        xy_pad = np.zeros((batch_size, max_n, 2), dtype=np.float32)
        for b, norm_xy in enumerate(xy_list):
            xy_pad[b, : len(norm_xy)] = norm_xy

        x_b = torch.from_numpy(imgs).to(device)
        cl_t = torch.from_numpy(cl_targets).to(device)
        grid = torch.from_numpy(xy_pad).unsqueeze(1).to(device)  # (B, 1, max_n, 2)

        emb_maps, valid_maps, cl_logits = model(x_b)

        # Single batched grid_sample per head to cut GPU launch overhead
        emb_sampled = F.grid_sample(
            emb_maps, grid, mode="bilinear", padding_mode="border", align_corners=True
        )[:, :, 0, :].transpose(1, 2)  # (B, max_n, emb_dim)
        valid_sampled = F.grid_sample(
            valid_maps, grid, mode="bilinear", padding_mode="border", align_corners=True
        )[:, 0, 0, :]  # (B, max_n)

        l_cl = F.binary_cross_entropy_with_logits(cl_logits, cl_t)
        inst_terms: list[torch.Tensor] = []
        valid_terms: list[torch.Tensor] = []

        for b in range(batch_size):
            n_b = len(xy_list[b])
            lbl_b = torch.from_numpy(lbl_list[b]).to(device)
            pt_valid_logits = valid_sampled[b, :n_b]
            pt_valid_targets = (lbl_b >= 0).float()

            bce = F.binary_cross_entropy_with_logits(
                pt_valid_logits, pt_valid_targets, reduction="none"
            )
            pos = lbl_b >= 0
            neg = ~pos
            if bool(pos.any().item()) and bool(neg.any().item()):
                valid_terms.append(0.72 * bce[pos].mean() + 0.28 * bce[neg].mean())
            else:
                valid_terms.append(bce.mean())

            if cl_targets[b] > 0.5:
                pt_embs = emb_sampled[b, :n_b]
                inst_terms.append(discriminative_instance_loss(pt_embs, lbl_b))

        l_valid = torch.stack(valid_terms).mean()
        l_inst = torch.stack(inst_terms).mean() if inst_terms else (emb_maps.sum() * 0.0)
        loss = l_inst + 0.8 * l_valid + 0.6 * l_cl

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        running["total"] += float(loss.item())
        running["inst"] += float(l_inst.item())
        running["valid"] += float(l_valid.item())
        running["cl"] += float(l_cl.item())

        if step % 50 == 0 or step == 1:
            loss_history.append(
                {
                    "step": float(step),
                    "total": float(loss.item()),
                    "inst": float(l_inst.item()),
                    "valid": float(l_valid.item()),
                    "cl": float(l_cl.item()),
                }
            )

        if step % log_every == 0:
            elapsed = time.perf_counter() - t_start
            print(
                f"  step {step:>4}/{total_steps} | "
                f"total={running['total']/log_every:.3f} "
                f"inst={running['inst']/log_every:.3f} "
                f"valid={running['valid']/log_every:.3f} "
                f"cl={running['cl']/log_every:.3f} | "
                f"{elapsed:.1f}s"
            )
            running = {"total": 0.0, "inst": 0.0, "valid": 0.0, "cl": 0.0}

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "loss_history": loss_history,
        },
        out,
    )
    print(f"Saved trained model to {out} (total {time.perf_counter() - t_start:.1f}s)")
    return out


if __name__ == "__main__":
    model_file = train_visual_cnn()
    # Quick held-out evaluation on all 10 2D benchmarks (seed=42): CNN v3 vs V5 vs V6
    from algo_v5_final import cluster_v5
    from algo_v6_spectral import cluster_v6
    from benchmarks_classic import CLASSIC_KINDS, adjusted_rand_index, generate_classic_2d
    from datasets import KINDS_2D, generate_2d

    all_ds = [(k, generate_2d(k, 100, seed=42)) for k in KINDS_2D] + [
        (k, generate_classic_2d(k, seed=42)) for k in CLASSIC_KINDS
    ]
    print("\n=== Held-out 10x 2D Benchmark (N=100, seed=42): Visual CNN v3 vs V5 vs V6 ===")
    print(f"{'dataset':<14} {'p_cl':<6} {'CNN K':<6} {'noise':<6} {'CNN ARI':<9} {'V5 ARI':<9} {'V6 ARI':<9} {'CNN ms'}")
    print("-" * 78)
    for name, ds in all_ds:
        rc = cluster_cnn_visual(ds.points, model_path=model_file)
        r5 = cluster_v5(ds.points)
        r6 = cluster_v6(ds.points)
        ca = "REFUSED" if rc.refused else f"{adjusted_rand_index(ds.labels, rc.labels):.3f}"
        a5 = "REFUSED" if r5.result.refused else f"{adjusted_rand_index(ds.labels, r5.result.labels):.3f}"
        a6 = "REFUSED" if r6.refused else f"{adjusted_rand_index(ds.labels, r6.labels):.3f}"
        print(
            f"{name:<14} {rc.clusterable_prob:<6.2f} {rc.n_clusters:<6} {rc.n_noise:<6} "
            f"{ca:<9} {a5:<9} {a6:<9} {rc.runtime_ms:.1f}"
        )
