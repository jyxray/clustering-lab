"""Render 2D diagnostic figures for the user's expanding-circle + dispersion algorithm."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from algo_radius_variance import (
    cluster_purity,
    radius_curve_from_history,
    radius_variance_cluster,
)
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

LABELS_2D = {
    "uniform": "均匀随机 Uniform",
    "blobs": "高斯团块 Blobs",
    "moons": "双月牙 Moons",
    "circles": "同心圆 Circles",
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


def _plot_clustered_points(
    ax: plt.Axes,
    points: np.ndarray,
    labels: np.ndarray,
    n_samples: int,
    min_major_size: int = 3,
) -> tuple[int, int]:
    """Color major clusters (>= min_major_size) vividly; fragments in muted gray."""
    unique_ids, counts = np.unique(labels, return_counts=True)
    major_mask = np.zeros(len(points), dtype=bool)
    major_count = 0
    for cid, cnt in zip(unique_ids, counts):
        if cnt >= min_major_size:
            major_mask |= labels == cid
            major_count += 1

    # Draw fragments underneath
    frag_mask = ~major_mask
    if np.any(frag_mask):
        ax.scatter(
            points[frag_mask, 0],
            points[frag_mask, 1],
            s=14 if n_samples == 100 else 6,
            color="#94a3b8",
            alpha=0.55 if n_samples == 100 else 0.45,
            edgecolors="none",
            zorder=2,
        )

    # Draw major clusters sorted by canonical cid (already sorted by descending size)
    color_idx = 0
    for cid, cnt in zip(unique_ids, counts):
        if cnt < min_major_size:
            continue
        m = labels == cid
        c = PALETTE[color_idx % len(PALETTE)]
        color_idx += 1
        ax.scatter(
            points[m, 0],
            points[m, 1],
            s=34 if n_samples == 100 else 11,
            color=c,
            alpha=0.88 if n_samples == 100 else 0.62,
            edgecolors="white" if n_samples == 100 else "none",
            linewidths=0.35 if n_samples == 100 else 0.0,
            zorder=3,
        )

    max_size = int(counts.max()) if len(counts) else 0
    return major_count, max_size


def _snapshot_at_radius(history, target_r: float):
    """Return the last snapshot whose radius <= target_r + eps."""
    chosen = None
    for snap in history:
        if snap.radius <= target_r + 1e-9:
            chosen = snap
    return chosen


def plot_fig4_strict_vs_rmax() -> tuple[Path, list[str]]:
    fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.2), dpi=180, facecolor="white")
    r_max_map = {"uniform": 0.90, "blobs": 1.80, "moons": 0.28, "circles": 1.00}
    logs: list[str] = []

    for col, kind in enumerate(KINDS_2D):
        ds = generate_2d(kind, 100, seed=42)
        span = float(np.ptp(ds.points, axis=0).max())

        # Row 0: strict first-radius lock
        t0 = time.perf_counter()
        res_strict = radius_variance_cluster(
            ds.points,
            r_init=0.005 * span,
            r_step=0.005 * span,
            score_mode="sum_sq_div_n",
            stop_after_first_radius=True,
            record_history=False,
        )
        dt0 = time.perf_counter() - t0
        ax0 = axes[0, col]
        _style_2d_axes(ax0)
        _set_equal_limits(ax0, ds.points)
        _, max_sz0 = _plot_clustered_points(ax0, ds.points, res_strict.labels, 100)
        ax0.set_title(
            f"{LABELS_2D[kind]}\nr_end={res_strict.final_radius:.3f} · K={res_strict.n_clusters} · max|C|={max_sz0}",
            fontsize=9.2,
            pad=7,
            color="#0f172a",
        )
        if col == 0:
            ax0.set_ylabel("原版直出（首破冰锁半径）\nY", fontsize=9.2, fontweight="bold", color="#1e293b")
        logs.append(
            f"fig4_strict  {kind:<8} N=100  r_end={res_strict.final_radius:.3f}  K={res_strict.n_clusters:<3} max|C|={max_sz0:<3} {dt0*1000:.1f}ms"
        )

        # Row 1: expanding up to r_max
        r_max = r_max_map[kind]
        t1 = time.perf_counter()
        res_exp = radius_variance_cluster(
            ds.points,
            r_init=0.01 * span,
            r_step=0.01 * span,
            r_max=r_max,
            score_mode="sum_sq_div_n",
            stop_after_first_radius=False,
            record_history=False,
        )
        dt1 = time.perf_counter() - t1
        ax1 = axes[1, col]
        _style_2d_axes(ax1)
        _set_equal_limits(ax1, ds.points)
        _, max_sz1 = _plot_clustered_points(ax1, ds.points, res_exp.labels, 100)
        if kind == "uniform":
            metric_str = f"max|C|={max_sz1}"
            pur_log = "n/a"
        else:
            pur = cluster_purity(res_exp.labels, ds.labels)
            metric_str = f"纯度={pur*100:.0f}%"
            pur_log = f"{pur:.3f}"
        ax1.set_title(
            f"{LABELS_2D[kind]}\nr_max={r_max:.2f} · K={res_exp.n_clusters} · {metric_str}",
            fontsize=9.2,
            pad=7,
            color="#0f172a",
        )
        ax1.set_xlabel("X", fontsize=8.5, color="#334155")
        if col == 0:
            ax1.set_ylabel("允许扩大至 r_max\nY", fontsize=9.2, fontweight="bold", color="#1e293b")
        logs.append(
            f"fig4_rmax    {kind:<8} N=100  r_max={r_max:.2f}  K={res_exp.n_clusters:<3} max|C|={max_sz1:<3} purity={pur_log} {dt1*1000:.1f}ms"
        )

    fig.suptitle(
        "你的思路实测（2D · N = 100 · seed = 42）：严格首破冰锁半径 vs 持续扩圆至 r_max",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.916,
        "灰色小点表示点数 < 3 的孤立点/碎片；彩色点为点数 ≥ 3 的主要簇（按簇规模降序固定配色）",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.07, top=0.835, wspace=0.22, hspace=0.35)

    out_path = OUT_DIR / "fig4_user_algo_strict_vs_rmax.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path, logs


def plot_fig5_evolution() -> tuple[Path, list[str]]:
    fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.2), dpi=180, facecolor="white")
    logs: list[str] = []

    configs = [
        (
            "blobs",
            [0.25, 0.65, 1.80, 2.70],
            ["① 起步碎簇", "② 局部吞并", "③ 平台期（完美 4 簇）", "④ 过度扩张（坍缩 1 簇）"],
            0.05,
            "高斯团块 Blobs",
        ),
        (
            "moons",
            [0.06, 0.16, 0.28, 0.36],
            ["① 起步碎簇", "② 沿弧生长", "③ 最佳分离（2 主簇+1 孤点）", "④ 跨缝桥接（纯度骤降）"],
            0.02,
            "双月牙 Moons",
        ),
    ]

    for row, (kind, target_radii, stage_titles, r_step, row_label) in enumerate(configs):
        ds = generate_2d(kind, 100, seed=42)
        res = radius_variance_cluster(
            ds.points,
            r_init=r_step,
            r_step=r_step,
            r_max=max(target_radii),
            score_mode="sum_sq_div_n",
            record_history=True,
            record_labels=True,
        )

        for col, (tr, stitle) in enumerate(zip(target_radii, stage_titles)):
            snap = _snapshot_at_radius(res.history, tr)
            assert snap is not None and snap.labels is not None
            ax = axes[row, col]
            _style_2d_axes(ax)
            _set_equal_limits(ax, ds.points, pad_ratio=0.16)

            # Draw translucent dashed search circles on stages ① and ② for top-3 largest clusters
            if col in (0, 1):
                top_mask = np.isin(snap.labels, [0, 1, 2])
                top_pts = ds.points[top_mask]
                if len(top_pts) > 28:
                    idx = np.linspace(0, len(top_pts) - 1, 28, dtype=int)
                    top_pts = top_pts[idx]
                for pt in top_pts:
                    circ = Circle(
                        (float(pt[0]), float(pt[1])),
                        radius=float(snap.radius),
                        fill=False,
                        linestyle="--",
                        linewidth=0.65,
                        alpha=0.30,
                        edgecolor="#475569",
                        zorder=1,
                    )
                    ax.add_patch(circ)

            _, max_sz = _plot_clustered_points(ax, ds.points, snap.labels, 100)
            pur = cluster_purity(snap.labels, ds.labels)
            ax.set_title(
                f"{stitle}\nr={snap.radius:.2f} · K={snap.n_clusters} · 纯度={pur*100:.0f}%",
                fontsize=9.2,
                pad=7,
                color="#0f172a",
            )
            if col == 0:
                ax.set_ylabel(f"{row_label}\nY", fontsize=9.5, fontweight="bold", color="#1e293b")
            if row == 1:
                ax.set_xlabel("X", fontsize=8.5, color="#334155")
            logs.append(
                f"fig5_evol    {kind:<8} stage={col+1} r={snap.radius:.2f}  K={snap.n_clusters:<3} max|C|={max_sz:<3} purity={pur:.3f}"
            )

    fig.suptitle(
        "扩散圆吞并过程演化（2D · N = 100 · seed = 42）：从起步碎簇到全局坍缩",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.916,
        "前两列虚线圆示意当前半径 r 下前 3 大簇的搜索范围；第三列处于稳定平台期，第四列继续扩圆会跨越簇间缝隙合并成 1 簇",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.07, top=0.835, wspace=0.22, hspace=0.35)

    out_path = OUT_DIR / "fig5_user_algo_evolution_2d.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path, logs


def _find_plateau_span(radii: np.ndarray, counts: np.ndarray, target_k: int) -> tuple[float, float] | None:
    hits = radii[counts == target_k]
    if hits.size == 0:
        return None
    return float(hits.min()), float(hits.max())


def plot_fig6_curve_and_n1000() -> tuple[Path, list[str]]:
    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.4), dpi=180, facecolor="white")
    logs: list[str] = []

    curve_specs = {
        "uniform": (0.04, 1.50, 0.30, None),
        "blobs": (0.04, 2.80, 0.65, 4),
        "moons": (0.015, 0.56, 0.20, 2),
        "circles": (0.03, 1.35, 0.65, 2),
    }

    for col, kind in enumerate(KINDS_2D):
        r_step, r_end, r_op_1000, target_k = curve_specs[kind]
        ds100 = generate_2d(kind, 100, seed=42)
        ds1000 = generate_2d(kind, 1000, seed=42)

        t0 = time.perf_counter()
        res100 = radius_variance_cluster(
            ds100.points, r_init=r_step, r_step=r_step, r_max=r_end, record_history=True, record_labels=False
        )
        res1000 = radius_variance_cluster(
            ds1000.points, r_init=r_step, r_step=r_step, r_max=r_end, record_history=True, record_labels=False
        )
        dt_curve = time.perf_counter() - t0

        rad100, k100 = radius_curve_from_history(res100.history)
        rad1000, k1000 = radius_curve_from_history(res1000.history)

        ax_top = axes[0, col]
        ax_top.set_facecolor("#f8fafc")
        ax_top.grid(True, which="both", color="#e2e8f0", linewidth=0.55, zorder=0)
        ax_top.set_axisbelow(True)
        for spine in ("top", "right"):
            ax_top.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax_top.spines[spine].set_color("#94a3b8")
            ax_top.spines[spine].set_linewidth(0.8)

        # Shade N=1000 plateau window if exact target_k exists
        plateau_note = ""
        if target_k is not None:
            span = _find_plateau_span(rad1000, k1000, target_k)
            if span is not None and span[1] > span[0]:
                ax_top.axvspan(span[0], span[1], color="#16a34a", alpha=0.14, label=f"N=1000 K={target_k} 平台")
                plateau_note = f"K={target_k}: [{span[0]:.2f}, {span[1]:.2f}]"
            else:
                # Try highlighting plateau where K <= 4 + small outliers on blobs
                span_any = _find_plateau_span(rad100, k100, target_k)
                if span_any is not None and span_any[1] > span_any[0]:
                    ax_top.axvspan(span_any[0], span_any[1], color="#ea580c", alpha=0.10, label=f"N=100 K={target_k} 平台")
                    plateau_note = f"N=100 K={target_k}: [{span_any[0]:.2f}, {span_any[1]:.2f}]"

        ax_top.step(rad100, k100, where="post", color="#ea580c", linestyle="--", linewidth=1.6, label="N=100")
        ax_top.step(rad1000, k1000, where="post", color="#2563eb", linewidth=1.9, label="N=1000")
        ax_top.axvline(r_op_1000, color="#dc2626", linestyle=":", linewidth=1.4, label=f"r={r_op_1000:.2f}")

        ax_top.set_yscale("log")
        ax_top.set_ylim(0.85, 1300)
        ax_top.set_yticks([1, 2, 4, 10, 30, 100, 300, 1000])
        ax_top.set_yticklabels(["1", "2", "4", "10", "30", "100", "300", "1000"], fontsize=7.5)
        ax_top.tick_params(axis="x", labelsize=7.5, colors="#475569")
        ax_top.set_xlabel("扩散半径 r", fontsize=8.3, color="#334155")
        if col == 0:
            ax_top.set_ylabel("簇数量 K（对数坐标）", fontsize=9.2, fontweight="bold", color="#1e293b")
        ax_top.set_title(
            f"{LABELS_2D[kind]}\n{plateau_note if plateau_note else '无明显平台（单调下滑）'}",
            fontsize=9.1,
            pad=7,
            color="#0f172a",
        )
        ax_top.legend(fontsize=6.8, loc="upper right", framealpha=0.88, edgecolor="#cbd5e1")

        # Bottom row: N=1000 clustered scatter at r_op_1000
        t1 = time.perf_counter()
        res_op = radius_variance_cluster(
            ds1000.points,
            r_init=r_step,
            r_step=r_step,
            r_max=r_op_1000,
            score_mode="sum_sq_div_n",
            record_history=False,
        )
        dt_op = time.perf_counter() - t1

        ax_bot = axes[1, col]
        _style_2d_axes(ax_bot)
        _set_equal_limits(ax_bot, ds1000.points)
        n_major, max_sz = _plot_clustered_points(ax_bot, ds1000.points, res_op.labels, 1000, min_major_size=3)

        if kind == "uniform":
            metric_str = f"主簇={n_major} · max|C|={max_sz}"
            pur_log = "n/a"
        else:
            pur = cluster_purity(res_op.labels, ds1000.labels)
            metric_str = f"主簇={n_major} · 纯度={pur*100:.1f}%"
            pur_log = f"{pur:.4f}"

        ax_bot.set_title(
            f"N=1000 @ r={r_op_1000:.2f}\n总簇={res_op.n_clusters} · {metric_str}",
            fontsize=9.0,
            pad=7,
            color="#0f172a",
        )
        ax_bot.set_xlabel("X", fontsize=8.5, color="#334155")
        if col == 0:
            ax_bot.set_ylabel("N = 1000 聚类效果\nY", fontsize=9.2, fontweight="bold", color="#1e293b")

        logs.append(
            f"fig6_n1000   {kind:<8} r={r_op_1000:.2f}  K={res_op.n_clusters:<3} major={n_major:<2} max|C|={max_sz:<4} "
            f"purity={pur_log} curve_t={dt_curve:.2f}s op_t={dt_op:.2f}s"
        )

    # Extra diagnostic check for blobs N=1000 chaining across radii
    blobs1000 = generate_2d("blobs", 1000, seed=42)
    logs.append("\n[Diagnostic: blobs N=1000 chaining check]")
    for r_chk in (0.65, 0.75, 0.85, 1.05, 1.15, 1.40):
        res_c = radius_variance_cluster(
            blobs1000.points, r_init=0.05, r_step=0.05, r_max=r_chk, record_history=False
        )
        _, cnts = np.unique(res_c.labels, return_counts=True)
        top_sizes = sorted([int(c) for c in cnts], reverse=True)[:6]
        pur = cluster_purity(res_c.labels, blobs1000.labels)
        logs.append(f"  r={r_chk:.2f} -> K={res_c.n_clusters:<3} top_sizes={top_sizes} purity={pur:.4f}")

    fig.suptitle(
        "密度影响与平台期规律（2D · seed = 42）：半径 r vs 簇数 K 曲线 与 N = 1000 效果",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.916,
        "红虚线标出下行 N=1000 所用的工作半径 r；注意 blobs 在 N=1000 下因极少数外围“桥点”使 K=4 无纯平台（主簇=4 且含若干离群小碎片）",
        ha="center",
        fontsize=9.1,
        color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.07, top=0.835, wspace=0.25, hspace=0.38)

    out_path = OUT_DIR / "fig6_radius_curve_and_n1000.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path, logs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p4, l4 = plot_fig4_strict_vs_rmax()
    p5, l5 = plot_fig5_evolution()
    p6, l6 = plot_fig6_curve_and_n1000()

    print("=== Run Summary ===")
    for line in l4 + [""] + l5 + [""] + l6:
        print(line)
    print("\nSaved figures:")
    for p in (p4, p5, p6):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
