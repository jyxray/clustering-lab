"""Render before-vs-after figures for the local k-NN ruler (scale invariance) upgrade."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from algo_radius_variance import (
    local_scale_distance_matrix,
    local_scale_variance_cluster,
    radius_variance_cluster,
)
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

TITLES = {
    "vary_density": "① 不同密度团块 (Varying Density)",
    "bridge": "② 噪点桥接哑铃 (Bridge / Chaining)",
    "overlap": "③ 轻微重叠团块 (Overlapping Blobs)",
    "bg_noise": "④ 均匀背景噪声 (Background Noise)",
    "anisotropic": "⑤ 平行拉长斜带 (Anisotropic Ellipses)",
    "spirals": "⑥ 稀疏双螺旋 (Two Spirals)",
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


def _set_equal_limits(ax: plt.Axes, points: np.ndarray, pad_ratio: float = 0.16) -> None:
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    half = 0.5 * span * (1.0 + 2.0 * pad_ratio)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)


def _plot_clustered(
    ax: plt.Axes, points: np.ndarray, labels: np.ndarray, min_major_size: int = 3
) -> None:
    unique_ids, counts = np.unique(labels, return_counts=True)
    major_mask = np.zeros(len(points), dtype=bool)
    for cid, cnt in zip(unique_ids, counts):
        if cnt >= min_major_size:
            major_mask |= labels == cid

    frag_mask = ~major_mask
    if np.any(frag_mask):
        ax.scatter(
            points[frag_mask, 0],
            points[frag_mask, 1],
            s=18,
            color="#94a3b8",
            alpha=0.65,
            edgecolors="none",
            zorder=2,
        )

    color_idx = 0
    for cid, cnt in zip(unique_ids, counts):
        if cnt < min_major_size:
            continue
        m = labels == cid
        ax.scatter(
            points[m, 0],
            points[m, 1],
            s=36,
            color=PALETTE[color_idx % len(PALETTE)],
            alpha=0.88,
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )
        color_idx += 1


def _sample_indices_per_cluster(labels: np.ndarray, per_cluster: int) -> list[int]:
    chosen: list[int] = []
    for cid in sorted(np.unique(labels[labels >= 0])):
        idxs = np.flatnonzero(labels == cid)
        if len(idxs) <= per_cluster:
            chosen.extend(idxs.tolist())
        else:
            pick = np.linspace(0, len(idxs) - 1, per_cluster, dtype=int)
            chosen.extend(idxs[pick].tolist())
    return chosen


def plot_fig10_mechanism() -> tuple[Path, list[str]]:
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.0), dpi=180, facecolor="white")
    logs: list[str] = []

    # Row 0: vary_density (N=100, seed=42)
    ds_vd = generate_classic_2d("vary_density", seed=42)
    _, scales_vd = local_scale_distance_matrix(ds_vd.points, k_neighbors=5)
    old_vd = sweep_oracle_best(ds_vd)
    new_vd = sweep_local_scale_best(ds_vd, k_neighbors=5)

    # Row 1: circles (N=100, seed=42)
    ds_ci = generate_2d("circles", 100, seed=42)
    _, scales_ci = local_scale_distance_matrix(ds_ci.points, k_neighbors=5)
    old_ci_res = radius_variance_cluster(
        ds_ci.points, r_init=0.05, r_step=0.05, r_max=1.00, record_history=False
    )
    old_ci_ari = adjusted_rand_index(ds_ci.labels, old_ci_res.labels)
    new_ci_res = local_scale_variance_cluster(
        ds_ci.points, k_neighbors=5, tau_init=0.05, tau_step=0.05, tau_max=1.11, record_history=False
    )
    new_ci_ari = adjusted_rand_index(ds_ci.labels, new_ci_res.labels)

    rows = [
        (
            "不同密度团块\nvary_density (N=100)",
            ds_vd,
            scales_vd,
            7,
            old_vd.best_labels,
            f"r*={old_vd.best_radius:.2f} · K={old_vd.best_k} (真值3) · ARI={old_vd.best_full_ari:.3f}",
            new_vd.best_labels,
            f"τ*={new_vd.best_radius:.2f} · K={new_vd.best_k} (真值3) · ARI={new_vd.best_full_ari:.3f} ({new_vd.best_full_ari - old_vd.best_full_ari:+.3f})",
        ),
        (
            "同心圆\ncircles (N=100)",
            ds_ci,
            scales_ci,
            9,
            old_ci_res.labels,
            f"r=1.00 · K={old_ci_res.n_clusters} (真值2) · ARI={old_ci_ari:.3f}",
            new_ci_res.labels,
            f"τ*=1.11 · K={new_ci_res.n_clusters} (真值2) · ARI={new_ci_ari:.3f} ({new_ci_ari - old_ci_ari:+.3f})",
        ),
    ]

    for r_idx, (row_lbl, ds, scales, per_c, old_lbl, old_sub, new_lbl, new_sub) in enumerate(rows):
        # Col 0: Local ruler visualization
        ax0 = axes[r_idx, 0]
        _style_2d_axes(ax0)
        _set_equal_limits(ax0, ds.points, pad_ratio=0.18)

        sample_idx = _sample_indices_per_cluster(ds.labels, per_c)
        for i in sample_idx:
            circ = Circle(
                (float(ds.points[i, 0]), float(ds.points[i, 1])),
                radius=float(scales[i]),
                fill=False,
                linestyle="--",
                linewidth=0.8,
                alpha=0.50,
                edgecolor="#475569",
                zorder=2,
            )
            ax0.add_patch(circ)

        sc = ax0.scatter(
            ds.points[:, 0],
            ds.points[:, 1],
            c=scales,
            cmap="viridis",
            s=36,
            alpha=0.92,
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax0, fraction=0.044, pad=0.03)
        cbar.ax.tick_params(labelsize=6.8, colors="#475569")
        cbar.set_label("尺子 s_i", fontsize=7.5, color="#334155")

        s_med = [float(np.median(scales[ds.labels == c])) for c in sorted(np.unique(ds.labels))]
        med_txt = " / ".join(f"{v:.2f}" for v in s_med)
        ax0.set_title(
            f"① 每个点的本地尺子 s_i (k=5)\n各真簇中位尺子: {med_txt}",
            fontsize=9.4,
            pad=8,
            color="#0f172a",
        )
        ax0.set_ylabel(f"{row_lbl}\nY", fontsize=9.2, fontweight="bold", color="#1e293b")
        ax0.set_xlabel("X", fontsize=8.5, color="#334155")

        # Col 1: Before (global absolute radius)
        ax1 = axes[r_idx, 1]
        _style_2d_axes(ax1)
        _set_equal_limits(ax1, ds.points, pad_ratio=0.16)
        _plot_clustered(ax1, ds.points, old_lbl, min_major_size=3)
        ax1.set_title(f"② 升级前：全局绝对半径\n{old_sub}", fontsize=9.4, pad=8, color="#0f172a")
        ax1.set_xlabel("X", fontsize=8.5, color="#334155")

        # Col 2: After (local-scale dimensionless threshold)
        ax2 = axes[r_idx, 2]
        _style_2d_axes(ax2)
        _set_equal_limits(ax2, ds.points, pad_ratio=0.16)
        _plot_clustered(ax2, ds.points, new_lbl, min_major_size=3)
        ax2.set_title(f"③ 升级后：局部尺子相对距离\n{new_sub}", fontsize=9.4, pad=8, color="#0f172a")
        ax2.set_xlabel("X", fontsize=8.5, color="#334155")

        logs.append(f"fig10 row={r_idx} median_scales=[{med_txt}]")

    fig.suptitle(
        "第一条公理落地：局部自适应尺子 d(i,j) / √(s_i·s_j) 原理与突破",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.920,
        "左列虚线圆示意各簇代表点的第 5 近邻尺子 s_i（密处小尺子、疏处大尺子）；中右对比升级前后效果",
        ha="center",
        fontsize=9.4,
        color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.06, top=0.845, wspace=0.25, hspace=0.35)

    out_path = OUT_DIR / "fig10_local_scale_mechanism.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path, logs


def plot_fig11_classic_6() -> tuple[Path, list[str]]:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2), dpi=180, facecolor="white")
    logs: list[str] = []

    logs.append(f"{'kind':<14} {'K_true':<6} {'old_ARI':<8} {'old_K':<6} {'new_ARI':<8} {'new_K':<6} {'tau*':<6} {'delta':<8}")
    logs.append("-" * 70)

    for idx, kind in enumerate(CLASSIC_KINDS):
        ds = generate_classic_2d(kind, seed=42)
        old = sweep_oracle_best(ds)
        new = sweep_local_scale_best(ds, k_neighbors=5)
        delta = new.best_full_ari - old.best_full_ari
        k_true = int(len(np.unique(ds.labels[ds.labels >= 0])))

        ax = axes[idx // 3, idx % 3]
        _style_2d_axes(ax)
        _set_equal_limits(ax, ds.points, pad_ratio=0.14)
        _plot_clustered(ax, ds.points, new.best_labels, min_major_size=3)

        sign_color = "#15803d" if delta > 0.01 else ("#b91c1c" if delta < -0.01 else "#0f172a")
        sub = f"τ*={new.best_radius:.2f} · K={new.best_k} (真值{k_true}) · 新ARI={new.best_full_ari:.3f} (Δ{delta:+.3f})"
        ax.set_title(f"{TITLES[kind]}\n{sub}", fontsize=9.4, pad=8, color=sign_color)
        ax.set_xlabel("X", fontsize=8.5, color="#334155")
        if idx % 3 == 0:
            ax.set_ylabel("Y", fontsize=8.5, color="#334155")

        logs.append(
            f"{kind:<14} {k_true:<6} {old.best_full_ari:<8.3f} {old.best_k:<6} "
            f"{new.best_full_ari:<8.3f} {new.best_k:<6} {new.best_radius:<6.2f} {delta:+.3f}"
        )

    # Extra log rows for original 2D benchmarks (N=100)
    for kind in ("blobs", "circles"):
        ds = generate_2d(kind, 100, seed=42)
        old = sweep_oracle_best(ds)
        new = sweep_local_scale_best(ds, k_neighbors=5)
        delta = new.best_full_ari - old.best_full_ari
        k_true = int(len(np.unique(ds.labels[ds.labels >= 0])))
        logs.append(
            f"{kind+'(orig)':<14} {k_true:<6} {old.best_full_ari:<8.3f} {old.best_k:<6} "
            f"{new.best_full_ari:<8.3f} {new.best_k:<6} {new.best_radius:<6.2f} {delta:+.3f}"
        )

    fig.suptitle(
        "升级版（局部尺子 k=5）在 6 大经典 100 点难题上的全面对比（seed = 42）",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.922,
        "标题绿色 = 明显提升，红色 = 暴露新副作用（孤立桥点/噪点借到了大尺子）；各题最优无量纲阈值 τ* 都稳定在 0.74~1.09 之间",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.06, top=0.855, wspace=0.22, hspace=0.35)

    out_path = OUT_DIR / "fig11_local_scale_on_classic_6.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path, logs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p10, l10 = plot_fig10_mechanism()
    p11, l11 = plot_fig11_classic_6()

    print("=== Local-Scale Upgrade Summary ===")
    for line in l10 + [""] + l11:
        print(line)
    print("\nSaved figures:")
    for p in (p10, p11):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
