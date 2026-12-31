"""Render V2 philosophy benchmark grid and V0 vs V1 vs V2 evolution chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algo_v2_philosophy import cluster_v2, hopkins_statistic
from benchmarks_classic import (
    CLASSIC_KINDS,
    adjusted_rand_index,
    generate_classic_2d,
    sweep_local_scale_best,
    sweep_oracle_best,
)
from datasets import generate_2d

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

SHORT_LABELS = {
    "uniform": "均匀随机\nUniform",
    "blobs": "高斯团块\nBlobs",
    "moons": "双月牙\nMoons",
    "circles": "同心圆\nCircles",
    "vary_density": "不同密度\nVaryDensity",
    "bridge": "桥接哑铃\nBridge",
    "bg_noise": "背景噪声\nBgNoise",
    "overlap": "轻微重叠\nOverlap",
    "anisotropic": "平行斜带\nAnisotropic",
    "spirals": "双螺旋\nSpirals",
}

GRID_TITLES = {
    "uniform": "均匀随机 Uniform",
    "blobs": "高斯团块 Blobs",
    "moons": "双月牙 Moons",
    "circles": "同心圆 Circles",
    "vary_density": "① 不同密度 Vary Density",
    "bridge": "② 桥接哑铃 Bridge",
    "bg_noise": "④ 背景噪声 Background Noise",
    "overlap": "③ 轻微重叠 Overlap",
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
    ax.tick_params(labelsize=7.5, colors="#475569")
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


def _load_all_10() -> dict:
    data = {
        "uniform": generate_2d("uniform", 100, seed=42),
        "blobs": generate_2d("blobs", 100, seed=42),
        "moons": generate_2d("moons", 100, seed=42),
        "circles": generate_2d("circles", 100, seed=42),
    }
    for k in CLASSIC_KINDS:
        data[k] = generate_classic_2d(k, seed=42)
    return data


def plot_fig12_grid(all_ds: dict, v2_results: dict) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(15.6, 9.0), dpi=180, facecolor="white")
    order = [
        "uniform",
        "blobs",
        "moons",
        "circles",
        "vary_density",
        "bridge",
        "bg_noise",
        "overlap",
    ]

    for idx, kind in enumerate(order):
        ds = all_ds[kind]
        res = v2_results[kind]
        ax = axes[idx // 4, idx % 4]
        _style_2d_axes(ax)
        _set_equal_limits(ax, ds.points)

        if res.refused:
            ax.scatter(
                ds.points[:, 0],
                ds.points[:, 1],
                s=28,
                marker="x",
                color="#64748b",
                alpha=0.55,
                linewidths=1.15,
                zorder=2,
            )
            ax.text(
                0.50,
                0.50,
                f"诚实拒识！\nHopkins H = {res.hopkins:.2f} < 0.58\n未发现显著簇结构",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8.8,
                fontweight="bold",
                color="#15803d",
                bbox=dict(
                    boxstyle="round,pad=0.45",
                    facecolor="#f0fdf4",
                    edgecolor="#4ade80",
                    linewidth=1.3,
                ),
                zorder=5,
            )
            sub = f"H={res.hopkins:.3f} · 已拒识（不瞎聚）"
            title_color = "#15803d"
        else:
            noise_mask = res.labels == -1
            if np.any(noise_mask):
                ax.scatter(
                    ds.points[noise_mask, 0],
                    ds.points[noise_mask, 1],
                    s=34,
                    marker="x",
                    color="#475569",
                    linewidths=1.4,
                    zorder=4,
                )
            for cid in range(res.n_clusters):
                m = res.labels == cid
                ax.scatter(
                    ds.points[m, 0],
                    ds.points[m, 1],
                    s=36,
                    color=PALETTE[cid % len(PALETTE)],
                    alpha=0.90,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                )
            k_true = int(len(np.unique(ds.labels[ds.labels >= 0])))
            ari = adjusted_rand_index(ds.labels, res.labels)
            sub = f"H={res.hopkins:.2f} · K={res.n_clusters}(真{k_true}) · 噪={res.n_noise} · ARI={ari:.3f}"
            title_color = "#15803d" if ari >= 0.85 else ("#b91c1c" if ari < 0.50 else "#0f172a")

        ax.set_title(f"{GRID_TITLES[kind]}\n{sub}", fontsize=9.1, pad=7, color=title_color)
        if idx // 4 == 1:
            ax.set_xlabel("X", fontsize=8.5, color="#334155")
        if idx % 4 == 0:
            ax.set_ylabel("Y", fontsize=8.5, color="#334155")

    fig.suptitle(
        "V2 你的哲学版（零调参 · 同一套固定参数）：8 大 100 点基准实测效果",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.918,
        "固定参数 k=9, min_snn=4, scale_ratio_max=2.2, min_core_size=7, assign_tau=1.05, Hopkins≥0.58 · 深灰 × 为算法识别出的噪点/拒识点",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.06, top=0.845, wspace=0.22, hspace=0.36)

    out_path = OUT_DIR / "fig12_v2_full_benchmark_grid.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig13_evolution_and_hopkins(
    all_ds: dict,
    v0_aris: dict,
    v1_aris: dict,
    v2_results: dict,
) -> Path:
    fig, (ax_bar, ax_h) = plt.subplots(
        1,
        2,
        figsize=(15.4, 6.4),
        dpi=180,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.72, 1.0]},
    )

    # Left panel: Grouped ARI bar chart across V0 / V1 / V2
    bar_keys = [
        "blobs",
        "moons",
        "circles",
        "vary_density",
        "bridge",
        "bg_noise",
        "overlap",
        "anisotropic",
    ]
    x = np.arange(len(bar_keys))
    w = 0.255

    y0 = [v0_aris[k] for k in bar_keys]
    y1 = [v1_aris[k] for k in bar_keys]
    y2 = [adjusted_rand_index(all_ds[k].labels, v2_results[k].labels) for k in bar_keys]

    ax_bar.set_facecolor("#f8fafc")
    ax_bar.grid(True, axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_bar.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_bar.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_bar.spines[spine].set_color("#94a3b8")

    b0 = ax_bar.bar(x - w, y0, width=w, color="#94a3b8", label="V0 原版全局圆（上帝视角最优 r*）", zorder=3)
    b1 = ax_bar.bar(x, y1, width=w, color="#0d9488", label="V1 局部尺子（上帝视角最优 τ*）", zorder=3)
    b2 = ax_bar.bar(x + w, y2, width=w, color="#2563eb", label="V2 你的哲学版（零调参固定参数！）", zorder=3)

    ax_bar.axhline(0.85, color="#16a34a", linestyle=":", linewidth=1.35, label="优秀线 ARI = 0.85", zorder=4)

    for rect, val in zip(b2, y2):
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            max(val, 0.0) + 0.022,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#1d4ed8",
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([SHORT_LABELS[k] for k in bar_keys], fontsize=8.0, color="#1e293b")
    ax_bar.set_ylim(0.0, 1.18)
    ax_bar.set_yticks([0.0, 0.25, 0.50, 0.75, 0.85, 1.0])
    ax_bar.set_ylabel("Full ARI（越高越好）", fontsize=9.2, fontweight="bold", color="#1e293b")
    ax_bar.set_title("① 三代演进 ARI 对比（N=100 · seed=42）", fontsize=10.8, pad=10, color="#0f172a")
    ax_bar.legend(fontsize=7.6, loc="upper right", framealpha=0.92, edgecolor="#cbd5e1", ncol=2)

    # Right panel: Horizontal Hopkins statistic bar chart across all 10 datasets
    h_items = sorted(
        [(k, v2_results[k].hopkins) for k in all_ds.keys()],
        key=lambda item: item[1],
    )
    hk_names = [SHORT_LABELS[k].replace("\n", " ") for k, _ in h_items]
    hk_vals = [v for _, v in h_items]
    hk_colors = ["#dc2626" if v < 0.58 else "#2563eb" for v in hk_vals]

    ax_h.set_facecolor("#f8fafc")
    ax_h.grid(True, axis="x", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_h.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_h.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_h.spines[spine].set_color("#94a3b8")

    yh = np.arange(len(h_items))
    bars_h = ax_h.barh(yh, hk_vals, height=0.66, color=hk_colors, alpha=0.88, zorder=3)
    ax_h.axvline(0.58, color="#dc2626", linestyle="--", linewidth=1.4, label="拒识门槛 H = 0.58", zorder=4)

    for rect, val in zip(bars_h, hk_vals):
        tag = f" {val:.3f} (拒识)" if val < 0.58 else f" {val:.3f}"
        x_txt = max(val, 0.58) + 0.015 if val < 0.58 else val + 0.012
        ax_h.text(
            x_txt,
            rect.get_y() + rect.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold" if val < 0.58 else "normal",
            color="#b91c1c" if val < 0.58 else "#1e293b",
        )

    ax_h.set_yticks(yh)
    ax_h.set_yticklabels(hk_names, fontsize=7.8, color="#1e293b")
    ax_h.set_xlim(0.0, 1.16)
    ax_h.set_xlabel("Hopkins 统计量 H（≈0.5 随机，>0.58 有结构）", fontsize=8.8, color="#334155")
    ax_h.set_title("② 公理一：诚实门控 Hopkins 检验", fontsize=10.8, pad=10, color="#0f172a")
    ax_h.legend(fontsize=7.6, loc="lower right", framealpha=0.92, edgecolor="#cbd5e1")

    fig.suptitle(
        "从 V0 到 V2：你的哲学让“零调参算法”在多数核心难题上反超了“上帝视角旧版”",
        fontsize=13.8,
        fontweight="bold",
        color="#0f172a",
        y=0.955,
    )
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.145, top=0.825, wspace=0.33)

    out_path = OUT_DIR / "fig13_v0_v1_v2_evolution_bar.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_ds = _load_all_10()
    v2_results = {k: cluster_v2(ds.points) for k, ds in all_ds.items()}

    v0_aris: dict[str, float] = {}
    v1_aris: dict[str, float] = {}
    print(f"{'dataset':<14} {'H':<6} {'V0* ARI':<8} {'V1* ARI':<8} {'V2 ARI':<10} {'V2 K':<5} {'noise':<5}")
    print("-" * 68)
    for k, ds in all_ds.items():
        if k == "uniform":
            v0_s = "n/a"
            v1_s = "n/a"
        else:
            v0_sw = sweep_oracle_best(ds)
            v1_sw = sweep_local_scale_best(ds, k_neighbors=5)
            v0_aris[k] = v0_sw.best_full_ari
            v1_aris[k] = v1_sw.best_full_ari
            v0_s = f"{v0_aris[k]:.3f}"
            v1_s = f"{v1_aris[k]:.3f}"

        r2 = v2_results[k]
        v2_s = "REFUSED" if r2.refused else f"{adjusted_rand_index(ds.labels, r2.labels):.3f}"
        print(f"{k:<14} {r2.hopkins:<6.3f} {v0_s:<8} {v1_s:<8} {v2_s:<10} {r2.n_clusters:<5} {r2.n_noise:<5}")

    p12 = plot_fig12_grid(all_ds, v2_results)
    p13 = plot_fig13_evolution_and_hopkins(all_ds, v0_aris, v1_aris, v2_results)
    print("\nSaved figures:")
    for p in (p12, p13):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
