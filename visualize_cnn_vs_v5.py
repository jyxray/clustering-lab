"""Render CNN feature maps, all 10 held-out benchmarks, and CNN vs V5 comparison figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from algo_cnn_visual import DEFAULT_MODEL_PATH, cluster_cnn_visual
from algo_v5_final import cluster_v5
from benchmarks_classic import CLASSIC_KINDS, adjusted_rand_index, generate_classic_2d
from datasets import KINDS_2D, generate_2d

# Configure Chinese font rendering on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent / "outputs"

PALETTE = [
    "#2563eb",
    "#ea580c",
    "#16a34a",
    "#9333ea",
    "#e11d48",
    "#0891b2",
    "#ca8a04",
    "#4f46e5",
    "#0d9488",
    "#db2777",
]

DISPLAY_NAMES = {
    "uniform": "均匀随机\nUniform",
    "blobs": "高斯团块\nBlobs",
    "moons": "双月牙\nMoons",
    "circles": "同心圆\nCircles",
    "vary_density": "不同密度\nVaryDensity",
    "bridge": "桥接哑铃\nBridge",
    "bg_noise": "背景噪声\nBgNoise",
    "overlap": "轻微重叠\nOverlap",
    "anisotropic": "平行斜带\nAnisotropic",
    "spirals": "稀疏双螺旋\nSpirals",
}


def _style_2d_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#f8fafc")
    ax.grid(True, color="#e2e8f0", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#94a3b8")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(labelsize=7.0, colors="#475569")
    ax.set_aspect("equal", adjustable="box")


def _set_equal_limits(ax: plt.Axes, points: np.ndarray, pad_ratio: float = 0.14) -> None:
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    half = 0.5 * span * (1.0 + 2.0 * pad_ratio)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)


def _emb_map_to_rgb(emb_map: np.ndarray, density: np.ndarray) -> np.ndarray:
    """Project 8-D pixel embedding map (8, H, W) to RGB via PCA fitted on occupied pixels."""
    c, h, w = emb_map.shape
    flat = emb_map.reshape(c, -1).T  # (H*W, 8)
    active = density.reshape(-1) > 0.08
    if int(active.sum()) < 4:
        active = np.ones(h * w, dtype=bool)
    x_act = flat[active]
    mu = x_act.mean(axis=0)
    xc = x_act - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    proj = (flat - mu) @ vt[:3].T  # (H*W, 3)

    # Percentile stretch using occupied pixels so colors stay vivid
    p_lo = np.percentile(proj[active], 3, axis=0)
    p_hi = np.percentile(proj[active], 97, axis=0)
    rgb = (proj - p_lo) / np.maximum(p_hi - p_lo, 1e-6)
    rgb = np.clip(rgb, 0.0, 1.0).reshape(h, w, 3)

    # Blend gently over light slate background using normalized point density alpha
    alpha = np.clip((density - 0.05) / 0.35, 0.0, 1.0)[:, :, None]
    bg = np.array([0.973, 0.980, 0.988], dtype=np.float32)  # #f8fafc
    return bg * (1.0 - alpha) + rgb * alpha


def _scatter_result(ax: plt.Axes, pts: np.ndarray, labels: np.ndarray, n_clusters: int) -> None:
    noise_mask = labels == -1
    if np.any(noise_mask):
        ax.scatter(
            pts[noise_mask, 0],
            pts[noise_mask, 1],
            s=32,
            marker="x",
            color="#475569",
            linewidths=1.35,
            zorder=4,
        )
    for cid in range(n_clusters):
        m = labels == cid
        ax.scatter(
            pts[m, 0],
            pts[m, 1],
            s=34,
            color=PALETTE[cid % len(PALETTE)],
            alpha=0.90,
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )


def plot_fig21_feature_maps(all_ds: dict, cnn_res: dict) -> Path:
    fig, axes = plt.subplots(4, 4, figsize=(14.8, 12.8), dpi=180, facecolor="white")
    rows = [
        ("blobs", "高斯团块\nBlobs"),
        ("overlap", "轻微重叠\nOverlap"),
        ("anisotropic", "平行斜带\nAnisotropic"),
        ("spirals", "稀疏双螺旋\nSpirals"),
    ]
    col_titles = [
        "① 输入密度图 (Ch 1: 64×64)",
        "② 浅层卷积激活 (enc1 均值)",
        "③ 8 维嵌入图 (PCA → RGB 染色)",
        "④ 最终 CNN 离散聚类结果",
    ]

    for r, (kind, row_lbl) in enumerate(rows):
        ds = all_ds[kind]
        rc = cnn_res[kind]

        # Col 0: input density channel 1 (flip origin='lower' to match scatter Y axis)
        ax0 = axes[r, 0]
        ax0.imshow(rc.input_image[1], origin="lower", cmap="viridis", interpolation="bilinear")
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_ylabel(f"{row_lbl}", fontsize=10.0, fontweight="bold", color="#1e293b")
        if r == 0:
            ax0.set_title(col_titles[0], fontsize=9.8, pad=8, color="#0f172a")

        # Col 1: shallow conv activation map (enc1 mean abs)
        ax1 = axes[r, 1]
        assert rc.enc1_map is not None
        act = np.mean(np.abs(rc.enc1_map), axis=0)
        ax1.imshow(act, origin="lower", cmap="magma", interpolation="bilinear")
        ax1.set_xticks([])
        ax1.set_yticks([])
        if r == 0:
            ax1.set_title(col_titles[1], fontsize=9.8, pad=8, color="#0f172a")

        # Col 2: 8-D instance embedding projected to RGB
        ax2 = axes[r, 2]
        rgb = _emb_map_to_rgb(rc.emb_map, rc.input_image[1])
        ax2.imshow(rgb, origin="lower", interpolation="bilinear")
        ax2.set_xticks([])
        ax2.set_yticks([])
        if r == 0:
            ax2.set_title(col_titles[2], fontsize=9.8, pad=8, color="#0f172a")

        # Col 3: Final discrete clusters
        ax3 = axes[r, 3]
        _style_2d_axes(ax3)
        _set_equal_limits(ax3, ds.points)
        if rc.refused:
            ax3.scatter(ds.points[:, 0], ds.points[:, 1], s=26, marker="x", color="#64748b", alpha=0.55)
            sub = f"拒识 (p={rc.clusterable_prob:.2f})"
        else:
            _scatter_result(ax3, ds.points, rc.labels, rc.n_clusters)
            k_true = int(len(np.unique(ds.labels[ds.labels >= 0])))
            ari = adjusted_rand_index(ds.labels, rc.labels)
            sub = f"K={rc.n_clusters}(真{k_true}) · 噪={rc.n_noise} · ARI={ari:.3f}"
        ax3.set_title(f"{col_titles[3]}\n{sub}" if r == 0 else sub, fontsize=9.3, pad=6, color="#0f172a")

    fig.suptitle(
        "深度视觉 CNN 内部透视：U-Net 如何像人眼一样“看图分簇”",
        fontsize=14.2,
        fontweight="bold",
        color="#0f172a",
        y=0.972,
    )
    fig.text(
        0.5,
        0.942,
        "网络把每组散点涂成 8 维颜色向量（第 3 列为 PCA 投影 RGB）：同一团/同一条螺旋臂被神经卷积直接染成同一种颜色！",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.03, top=0.90, wspace=0.16, hspace=0.22)

    out_path = OUT_DIR / "fig21_cnn_feature_maps.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig22_all_10(all_ds: dict, cnn_res: dict) -> Path:
    fig, axes = plt.subplots(2, 5, figsize=(16.4, 7.6), dpi=180, facecolor="white")
    order = [
        "uniform",
        "blobs",
        "moons",
        "circles",
        "vary_density",
        "bridge",
        "bg_noise",
        "overlap",
        "anisotropic",
        "spirals",
    ]

    for idx, kind in enumerate(order):
        ds = all_ds[kind]
        rc = cnn_res[kind]
        ax = axes[idx // 5, idx % 5]
        _style_2d_axes(ax)
        _set_equal_limits(ax, ds.points)

        name = DISPLAY_NAMES[kind].replace("\n", " ")
        if rc.refused:
            ax.scatter(ds.points[:, 0], ds.points[:, 1], s=24, marker="x", color="#64748b", alpha=0.55)
            ax.text(
                0.50,
                0.50,
                f"诚实拒识\np={rc.clusterable_prob:.2f} < 0.50",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color="#15803d",
                bbox=dict(boxstyle="round,pad=0.38", facecolor="#f0fdf4", edgecolor="#4ade80", linewidth=1.2),
            )
            sub = f"p={rc.clusterable_prob:.2f} · 拒识 · {rc.runtime_ms:.1f}ms"
            tcol = "#15803d" if kind == "uniform" else "#b91c1c"
        else:
            _scatter_result(ax, ds.points, rc.labels, rc.n_clusters)
            k_true = int(len(np.unique(ds.labels[ds.labels >= 0])))
            ari = adjusted_rand_index(ds.labels, rc.labels)
            sub = f"K={rc.n_clusters}(真{k_true}) · ARI={ari:.3f} · {rc.runtime_ms:.1f}ms"
            tcol = "#15803d" if ari >= 0.85 else ("#b91c1c" if ari < 0.50 else "#0f172a")

        ax.set_title(f"{name}\n{sub}", fontsize=8.8, pad=6, color=tcol)

    fig.suptitle(
        "深度视觉 CNN（未见过 seed=42 测试集）在全部 10 道 2D 基准上的实测结果",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.916,
        "训练数据全程程序化随机生成（零泄漏）；测试时仅需一次 GPU 前向传播即可同时输出分簇、噪点（深灰 ×）和可聚类概率 p",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.055, top=0.835, wspace=0.20, hspace=0.34)

    out_path = OUT_DIR / "fig22_cnn_all_10_benchmarks.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig23_head_to_head(all_ds: dict, cnn_res: dict, v5_res: dict, loss_hist: list) -> Path:
    fig, (ax_bar, ax_loss) = plt.subplots(
        1,
        2,
        figsize=(15.4, 6.5),
        dpi=180,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.58, 1.0]},
    )

    order = [
        "blobs",
        "moons",
        "circles",
        "vary_density",
        "bridge",
        "bg_noise",
        "overlap",
        "anisotropic",
        "spirals",
        "uniform",
    ]
    y_v5 = []
    y_cnn = []
    for k in order:
        ds = all_ds[k]
        r5 = v5_res[k]
        rc = cnn_res[k]
        if k == "uniform":
            # Score honest refusal as 1.0 for clean visual comparison
            y_v5.append(1.0 if r5.result.refused else 0.0)
            y_cnn.append(1.0 if rc.refused else 0.0)
        else:
            y_v5.append(0.0 if r5.result.refused else adjusted_rand_index(ds.labels, r5.result.labels))
            y_cnn.append(0.0 if rc.refused else adjusted_rand_index(ds.labels, rc.labels))

    x = np.arange(len(order))
    w = 0.36
    ax_bar.set_facecolor("#f8fafc")
    ax_bar.grid(True, axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_bar.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_bar.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_bar.spines[spine].set_color("#94a3b8")

    b5 = ax_bar.bar(x - w / 2, y_v5, width=w, color="#2563eb", alpha=0.90, label="V5 纯几何（零训练 · 2D/3D通用）", zorder=3)
    bc = ax_bar.bar(x + w / 2, y_cnn, width=w, color="#ea580c", alpha=0.90, label="Visual CNN（U-Net 深度学习 · 2D）", zorder=3)
    ax_bar.axhline(0.85, color="#16a34a", linestyle=":", linewidth=1.35, label="优秀线 0.85", zorder=4)

    for rect, val, k in zip(bc, y_cnn, order):
        lbl = "拒识" if k == "uniform" and val == 1.0 else f"{val:.2f}"
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            max(val, 0.0) + 0.022,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#c2410c",
        )
    # Mark V5 spirals refusal clearly
    sp_idx = order.index("spirals")
    ax_bar.text(
        b5[sp_idx].get_x() + b5[sp_idx].get_width() / 2.0,
        0.022,
        "拒识",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#1d4ed8",
        fontweight="bold",
    )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([DISPLAY_NAMES[k] for k in order], fontsize=7.6, color="#1e293b")
    ax_bar.set_ylim(0.0, 1.18)
    ax_bar.set_yticks([0.0, 0.25, 0.50, 0.75, 0.85, 1.0])
    ax_bar.set_ylabel("Full ARI（uniform 诚实拒识记 1.0）", fontsize=9.0, fontweight="bold", color="#1e293b")
    ax_bar.set_title("① 正面 PK：V5 纯几何 vs Visual CNN（10 道 2D 基准）", fontsize=10.6, pad=10, color="#0f172a")
    ax_bar.legend(fontsize=7.6, loc="upper right", framealpha=0.92, edgecolor="#cbd5e1", ncol=2)

    # Right panel: training loss curves
    steps = [h["step"] for h in loss_hist]
    ax_loss.set_facecolor("#f8fafc")
    ax_loss.grid(True, color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_loss.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_loss.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_loss.spines[spine].set_color("#94a3b8")

    ax_loss.plot(steps, [h["total"] for h in loss_hist], color="#0f172a", linewidth=1.8, label="总损失 L_total")
    ax_loss.plot(steps, [h["inst"] for h in loss_hist], color="#ea580c", linewidth=1.4, alpha=0.88, label="拉近/推远 L_inst")
    ax_loss.plot(steps, [h["valid"] for h in loss_hist], color="#2563eb", linewidth=1.2, alpha=0.82, label="噪点识别 L_valid")
    ax_loss.plot(steps, [h["cl"] for h in loss_hist], color="#16a34a", linewidth=1.2, alpha=0.82, label="诚实拒识 L_cl")
    ax_loss.set_xlabel("训练步数 (step · 每步 32 张新随机图)", fontsize=8.8, color="#334155")
    ax_loss.set_ylabel("Loss（越低越好）", fontsize=9.0, fontweight="bold", color="#1e293b")
    ax_loss.set_title("② U-Net 在线训练收敛曲线（RTX 5060）", fontsize=10.6, pad=10, color="#0f172a")
    ax_loss.set_ylim(0.0, None)
    ax_loss.legend(fontsize=7.6, loc="upper right", framealpha=0.92, edgecolor="#cbd5e1")

    fig.suptitle(
        "纯几何 V5 vs 深度视觉卷积 CNN：两条技术路线各有所长",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.958,
    )
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.145, top=0.825, wspace=0.25)

    out_path = OUT_DIR / "fig23_cnn_vs_v5_head_to_head.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(DEFAULT_MODEL_PATH, map_location="cpu", weights_only=False)
    loss_hist = ckpt.get("loss_history", [])

    all_ds = {k: generate_2d(k, 100, seed=42) for k in KINDS_2D}
    for k in CLASSIC_KINDS:
        all_ds[k] = generate_classic_2d(k, seed=42)

    # Warm up GPU cache once so timing reflects real inference latency
    _ = cluster_cnn_visual(all_ds["blobs"].points, return_features=True)

    cnn_res = {k: cluster_cnn_visual(ds.points, return_features=True) for k, ds in all_ds.items()}
    v5_res = {k: cluster_v5(ds.points) for k, ds in all_ds.items()}

    print(f"{'dataset':<14} {'p_cl':<6} {'CNN K':<6} {'noise':<6} {'CNN ARI':<9} {'V5 ARI':<9} {'CNN ms'}")
    print("-" * 68)
    for k, ds in all_ds.items():
        rc = cnn_res[k]
        r5 = v5_res[k]
        ca = "REFUSED" if rc.refused else f"{adjusted_rand_index(ds.labels, rc.labels):.3f}"
        a5 = "REFUSED" if r5.result.refused else f"{adjusted_rand_index(ds.labels, r5.result.labels):.3f}"
        print(f"{k:<14} {rc.clusterable_prob:<6.2f} {rc.n_clusters:<6} {rc.n_noise:<6} {ca:<9} {a5:<9} {rc.runtime_ms:.1f}")

    p21 = plot_fig21_feature_maps(all_ds, cnn_res)
    p22 = plot_fig22_all_10(all_ds, cnn_res)
    p23 = plot_fig23_head_to_head(all_ds, cnn_res, v5_res, loss_hist)
    print("\nSaved figures:")
    for p in (p21, p22, p23):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
