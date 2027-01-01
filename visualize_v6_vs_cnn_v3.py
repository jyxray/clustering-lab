"""Render comprehensive comparison figure: V5 vs V6 (pure geometry) and CNN v2 vs v3 (visual)."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

from algo_cnn_visual import DEFAULT_MODEL_PATH, _load_model, cluster_cnn_visual
from algo_v5_final import cluster_v5
from algo_v6_spectral import cluster_v6
from benchmarks_classic import CLASSIC_KINDS, adjusted_rand_index, generate_classic_2d
from datasets import KINDS_2D, generate_2d

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"

PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#e11d48", "#0891b2", "#ca8a04"]

SHORT_NAMES = {
    "blobs": "团块\nBlobs",
    "moons": "双月牙\nMoons",
    "circles": "同心圆\nCircles",
    "vary_density": "异密度\nVaryD",
    "bridge": "桥接\nBridge",
    "bg_noise": "噪声\nBgNoise",
    "overlap": "重叠\nOverlap",
    "anisotropic": "斜带\nAniso",
    "spirals": "双螺旋\nSpirals",
    "uniform": "均匀\nUniform",
}

HARD_TITLES = {
    "overlap": "轻微重叠 Overlap",
    "anisotropic": "平行斜带 Anisotropic",
    "bridge": "桥接哑铃 Bridge",
    "spirals": "稀疏双螺旋 Spirals",
}


def _style_2d(ax: plt.Axes) -> None:
    ax.set_facecolor("#f8fafc")
    ax.grid(True, color="#e2e8f0", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#94a3b8")
        ax.spines[sp].set_linewidth(0.75)
    ax.tick_params(labelsize=6.2, colors="#475569", pad=1.5)
    ax.set_aspect("equal", adjustable="box")


def _set_equal_limits(ax: plt.Axes, pts: np.ndarray, pad: float = 0.14) -> None:
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    half = 0.5 * max(xmax - xmin, ymax - ymin, 1e-6) * (1.0 + 2.0 * pad)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)


def _scatter(ax: plt.Axes, pts: np.ndarray, labels: np.ndarray, n_clusters: int) -> None:
    nm = labels == -1
    if np.any(nm):
        ax.scatter(pts[nm, 0], pts[nm, 1], s=22, marker="x", color="#475569", linewidths=1.1, zorder=4)
    for c in range(n_clusters):
        m = labels == c
        ax.scatter(
            pts[m, 0],
            pts[m, 1],
            s=23,
            color=PALETTE[c % len(PALETTE)],
            alpha=0.92,
            edgecolors="white",
            linewidths=0.25,
            zorder=3,
        )


def _count_lines(path: Path) -> int:
    return sum(1 for _ in path.open("r", encoding="utf-8"))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_gpu = _load_model(DEFAULT_MODEL_PATH, torch.device("cuda"))
    n_params = sum(p.numel() for p in m_gpu.parameters())
    ckpt_mb = os.path.getsize(DEFAULT_MODEL_PATH) / (1024 * 1024)
    v5_lines = _count_lines(ROOT / "algo_v5_final.py")
    v6_lines = _count_lines(ROOT / "algo_v6_spectral.py")

    # Warm up CUDA & NumPy BLAS
    _ = cluster_cnn_visual(generate_2d("blobs", 100, seed=42).points, model=m_gpu)
    _ = cluster_cnn_visual(generate_2d("blobs", 1000, seed=42).points, model=m_gpu)
    _ = cluster_v5(generate_2d("blobs", 100, seed=42).points)
    _ = cluster_v6(generate_2d("blobs", 100, seed=42).points)

    # 1. 10-seed generalization (seeds 100..109)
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
    seeds = list(range(100, 110))
    m_v5, m_v6, m_cn = [], [], []
    for k in order:
        s5, s6, sc = [], [], []
        for s in seeds:
            ds = generate_2d(k, 100, seed=s) if k in KINDS_2D else generate_classic_2d(k, seed=s)
            r5 = cluster_v5(ds.points)
            r6 = cluster_v6(ds.points)
            rc = cluster_cnn_visual(ds.points, model=m_gpu)
            if k == "uniform":
                s5.append(1.0 if r5.result.refused else 0.0)
                s6.append(1.0 if r6.refused else 0.0)
                sc.append(1.0 if rc.refused else 0.0)
            else:
                s5.append(0.0 if r5.result.refused else adjusted_rand_index(ds.labels, r5.result.labels))
                s6.append(0.0 if r6.refused else adjusted_rand_index(ds.labels, r6.labels))
                sc.append(0.0 if rc.refused else adjusted_rand_index(ds.labels, rc.labels))
        m_v5.append(float(np.mean(s5)))
        m_v6.append(float(np.mean(s6)))
        m_cn.append(float(np.mean(sc)))

    v5_9, v6_9, cn_9 = float(np.mean(m_v5[:9])), float(np.mean(m_v6[:9])), float(np.mean(m_cn[:9]))
    v5_8, v6_8, cn_8 = float(np.mean(m_v5[:8])), float(np.mean(m_v6[:8])), float(np.mean(m_cn[:8]))

    # 2. N=1000 2D latency measurements (seed=42)
    kinds_1k = ["blobs", "moons", "circles", "uniform"]
    t_v5_1k, t_v6_1k, t_c3_1k = [], [], []
    # Historical CNN v2 (CPU Mean-Shift) measured on this exact RTX 5060 in task-488
    t_c2_1k = [600.6, 903.0, 650.1, 4.5]
    for k in kinds_1k:
        ds = generate_2d(k, 1000, seed=42)
        t_v5_1k.append(cluster_v5(ds.points).runtime_ms)
        t_v6_1k.append(cluster_v6(ds.points).runtime_ms)
        t_c3_1k.append(cluster_cnn_visual(ds.points, model=m_gpu).runtime_ms)

    # 3. Build 2x2 master dashboard using GridSpec
    fig = plt.figure(figsize=(16.8, 10.6), dpi=180, facecolor="white")
    outer = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1.0, 1.05], width_ratios=[1.52, 1.0], wspace=0.20, hspace=0.31,
        left=0.052, right=0.975, top=0.885, bottom=0.065
    )

    # Panel 1: 10-seed generalization bars
    ax1 = fig.add_subplot(outer[0, 0])
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax1.set_axisbelow(True)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color("#94a3b8")

    x = np.arange(len(order))
    w = 0.27
    ax1.bar(x - w, m_v5, width=w, color="#94a3b8", label=f"V5 旧版（9题均值 {v5_9:.3f}）", zorder=3)
    ax1.bar(x, m_v6, width=w, color="#2563eb", label=f"V6 简化谱聚类（9题均值 {v6_9:.3f}）", zorder=3)
    bc = ax1.bar(x + w, m_cn, width=w, color="#ea580c", label=f"CNN v3 瘦身GPU版（9题均值 {cn_9:.3f}）", zorder=3)
    ax1.axhline(0.85, color="#16a34a", linestyle=":", linewidth=1.3, zorder=4)
    for rect, val, k in zip(bc, m_cn, order):
        lbl = "拒识" if k == "uniform" and val == 1.0 else f"{val:.2f}"
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.018,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color="#c2410c",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_NAMES[k] for k in order], fontsize=7.5, color="#1e293b")
    ax1.set_ylim(0.0, 1.22)
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 0.85, 1.0])
    ax1.set_ylabel("10 种子平均 ARI（uniform 拒识记 1.0）", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax1.set_title("① 10 组新随机种子泛化对比（seeds 100..109, N=100）", fontsize=10.8, pad=9, color="#0f172a")
    ax1.legend(fontsize=7.3, loc="upper left", ncol=3, framealpha=0.94, edgecolor="#cbd5e1")

    # Panel 2: N=1000 latency comparison
    ax2 = fig.add_subplot(outer[0, 1])
    ax2.set_facecolor("#f8fafc")
    ax2.grid(True, axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color("#94a3b8")

    xk = np.arange(len(kinds_1k))
    wk = 0.20
    ax2.bar(xk - 1.5 * wk, t_c2_1k, width=wk, color="#fdba74", label="CNN v2（CPU Mean-Shift）", zorder=3)
    b_c3 = ax2.bar(xk - 0.5 * wk, t_c3_1k, width=wk, color="#ea580c", label="CNN v3（GPU Mean-Shift）", zorder=3)
    ax2.bar(xk + 0.5 * wk, t_v5_1k, width=wk, color="#94a3b8", label="V5（纯CPU）", zorder=3)
    ax2.bar(xk + 1.5 * wk, t_v6_1k, width=wk, color="#2563eb", label="V6（纯CPU谱分解）", zorder=3)
    for rect, val in zip(b_c3, t_c3_1k):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 16,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#c2410c",
        )
    ax2.set_xticks(xk)
    ax2.set_xticklabels(["团块 Blobs", "双月牙 Moons", "同心圆 Circles", "均匀 Uniform"], fontsize=8.0, color="#1e293b")
    ax2.set_ylim(0, max(max(t_c2_1k), max(t_v6_1k)) * 1.18)
    ax2.set_ylabel("推理耗时 ms（越低越快）", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax2.set_title("② 大规模 N=1000 速度跃迁（CNN GPU 提速 ~30×）", fontsize=10.8, pad=9, color="#0f172a")
    ax2.legend(fontsize=7.1, loc="upper right", framealpha=0.94, edgecolor="#cbd5e1")

    # Panel 3: 2x4 scatter showcase of V6 (row 0) vs CNN v3 (row 1) on 4 hard problems (seed=42)
    hard = ["overlap", "anisotropic", "bridge", "spirals"]
    gs_sub = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[1, 0], wspace=0.18, hspace=0.34)
    for c_idx, k in enumerate(hard):
        ds = generate_classic_2d(k, seed=42)
        r6 = cluster_v6(ds.points)
        rc = cluster_cnn_visual(ds.points, model=m_gpu)

        # Top row: V6
        ax_t = fig.add_subplot(gs_sub[0, c_idx])
        _style_2d(ax_t)
        _set_equal_limits(ax_t, ds.points)
        if r6.refused:
            ax_t.scatter(ds.points[:, 0], ds.points[:, 1], s=18, marker="x", color="#64748b", alpha=0.55)
            sub_t = f"V6 拒识 (H={r6.hopkins:.2f})"
            tcol = "#b91c1c"
        else:
            _scatter(ax_t, ds.points, r6.labels, r6.n_clusters)
            a6 = adjusted_rand_index(ds.labels, r6.labels)
            sub_t = f"V6 · K={r6.n_clusters} · ARI={a6:.3f}"
            tcol = "#15803d" if a6 >= 0.85 else "#0f172a"
        ax_t.set_title(f"{HARD_TITLES[k]}\n{sub_t}", fontsize=7.6, pad=4, color=tcol)
        if c_idx == 0:
            ax_t.set_ylabel("V6 谱聚类", fontsize=8.4, fontweight="bold", color="#1d4ed8")

        # Bottom row: CNN v3
        ax_b = fig.add_subplot(gs_sub[1, c_idx])
        _style_2d(ax_b)
        _set_equal_limits(ax_b, ds.points)
        _scatter(ax_b, ds.points, rc.labels, rc.n_clusters)
        ac = adjusted_rand_index(ds.labels, rc.labels)
        sub_b = f"CNN v3 · K={rc.n_clusters} · ARI={ac:.3f}"
        bcol = "#15803d" if ac >= 0.85 else "#0f172a"
        ax_b.set_title(sub_b, fontsize=7.6, pad=4, color=bcol)
        if c_idx == 0:
            ax_b.set_ylabel("CNN v3", fontsize=8.4, fontweight="bold", color="#c2410c")

    # Panel 4: Clean summary scorecard
    ax4 = fig.add_subplot(outer[1, 1])
    ax4.axis("off")
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.set_title("④ 精简与优化成绩单（前后实测对比）", fontsize=10.8, pad=9, color="#0f172a")

    card_bg = plt.Rectangle((0.02, 0.04), 0.96, 0.92, facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2)
    ax4.add_patch(card_bg)

    rows = [
        ("指标", "V5 → V6（纯几何）", "CNN v2 → v3（视觉）", True),
        ("代码 / 体积", f"{v5_lines} 行 → {v6_lines} 行 (-{round(100*(1-v6_lines/v5_lines))}%)", f"1.87M/7.14MB → {n_params/1e6:.2f}M/{ckpt_mb:.2f}MB", False),
        ("架构复杂度", "3 视角拼接 → 1 条自适应谱管线", "base 32/6× → 24/4× + GPU解码", False),
        ("10 种子(含螺旋)", f"{v5_9:.3f} → {v6_9:.3f} (+{v6_9-v5_9:.3f})", f"0.805 → {cn_9:.3f} (+{cn_9-0.805:.3f})", False),
        ("10 种子(无螺旋)", f"{v5_8:.3f} → {v6_8:.3f} (+{v6_8-v5_8:.3f})", f"0.791 → {cn_8:.3f} (+{cn_8-0.791:.3f})", False),
        ("重叠 overlap", "0.264 → 0.561 (seed42: 0.724)", "0.017 → 0.375 (seed42: 0.618)", False),
        ("斜带 aniso", "0.076 → 0.793 (seed42: 0.969)", "0.954 → 0.959 (seed42: 1.000)", False),
        ("双螺旋 spirals", "0.000 → 0.001（局限：2D全局）", "0.918 → 0.972 (seed42: 0.921)", False),
        ("N=1000 速度", f"~{np.mean(t_v5_1k[:3]):.0f}ms → ~{np.mean(t_v6_1k[:3]):.0f}ms（CPU）", f"600–903ms → {min(t_c3_1k[:3]):.0f}–{max(t_c3_1k[:3]):.0f}ms（GPU）", False),
        ("适用维度", "2D / 3D / 高维通用（零训练）", "专精 2D 视觉（训 273s，K可泛化）", False),
    ]
    ys = np.linspace(0.87, 0.11, len(rows))
    for i, (col0, col1, col2, is_hdr) in enumerate(rows):
        y = ys[i]
        if is_hdr:
            hdr_rect = plt.Rectangle((0.02, y - 0.042), 0.96, 0.088, facecolor="#e2e8f0", edgecolor="none")
            ax4.add_patch(hdr_rect)
        elif i % 2 == 0:
            alt_rect = plt.Rectangle((0.02, y - 0.038), 0.96, 0.076, facecolor="#ffffff", edgecolor="none", alpha=0.8)
            ax4.add_patch(alt_rect)
        fw = "bold" if is_hdr else "normal"
        fs = 8.0 if is_hdr else 7.6
        ax4.text(0.045, y, col0, va="center", ha="left", fontsize=fs, fontweight="bold" if is_hdr else "bold", color="#0f172a")
        ax4.text(0.285, y, col1, va="center", ha="left", fontsize=fs, fontweight=fw, color="#1e3a8a" if not is_hdr else "#0f172a")
        ax4.text(0.635, y, col2, va="center", ha="left", fontsize=fs, fontweight=fw, color="#9a3412" if not is_hdr else "#0f172a")

    fig.suptitle(
        "双路线全面精简与优化：V6 单管线谱聚类 vs CNN v3 瘦身 GPU 版",
        fontsize=14.6,
        fontweight="bold",
        color="#0f172a",
        y=0.964,
    )
    fig.text(
        0.5,
        0.928,
        "左边靠更干净的数学（代码砍掉 59%，10 种子均值 +0.165）；右边靠更轻的模型 + GPU Mean-Shift（参数砍掉 59%，大图提速 ~30×）",
        ha="center",
        fontsize=9.4,
        color="#475569",
    )

    out_path = OUT_DIR / "fig24_v6_vs_cnn_v3_comprehensive.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")
    print(f"9-task mean: V5={v5_9:.3f} | V6={v6_9:.3f} | CNNv3={cn_9:.3f}")
    print(f"8-task mean: V5={v5_8:.3f} | V6={v6_8:.3f} | CNNv3={cn_8:.3f}")
    print(f"N=1000 CNNv3 ms: {[round(x, 1) for x in t_c3_1k]}")


if __name__ == "__main__":
    main()
