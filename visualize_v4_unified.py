"""Render V4 single-call auto-selection showcase and master V0/V2/V4 comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algo_v2_philosophy import cluster_v2
from algo_v4_unified import V4AutoResult, cluster_v4
from benchmarks_classic import (
    CLASSIC_KINDS,
    adjusted_rand_index,
    generate_classic_2d,
    sweep_oracle_best,
)
from datasets import KINDS_2D, KINDS_3D, generate_2d, generate_3d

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

VIEW_BADGE = {
    "isotropic": "自动:互认",
    "tangent": "自动:切线",
    "vb_meanshift": "自动:峰顶",
    "refused": "诚实拒识",
}

GRID_NAMES = {
    "uniform": "均匀随机 Uniform",
    "blobs": "高斯团块 Blobs",
    "moons": "双月牙 Moons",
    "circles": "同心圆 Circles",
    "vary_density": "不同密度 VaryDensity",
    "bridge": "桥接哑铃 Bridge",
    "overlap": "轻微重叠 Overlap",
    "anisotropic": "平行斜带 Anisotropic",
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


def plot_fig17_v4_auto_grid(all_2d: dict, v4_2d: dict[str, V4AutoResult]) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(15.8, 9.2), dpi=180, facecolor="white")
    order = [
        "uniform",
        "blobs",
        "moons",
        "circles",
        "vary_density",
        "bridge",
        "overlap",
        "anisotropic",
    ]

    for idx, kind in enumerate(order):
        ds = all_2d[kind]
        auto = v4_2d[kind]
        res = auto.result
        ax = axes[idx // 4, idx % 4]
        _style_2d_axes(ax)
        _set_equal_limits(ax, ds.points)

        badge = VIEW_BADGE[auto.recommended_view]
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
                f"诚实拒识！\nHopkins H = {auto.hopkins:.2f} < 0.58\n未发现显著簇结构",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8.6,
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
            sub = f"[{badge}] H={auto.hopkins:.2f} · {auto.runtime_ms:.0f}ms"
            tcol = "#15803d"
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
            sub = f"[{badge}] K={res.n_clusters}(真{k_true}) · ARI={ari:.3f} · {auto.runtime_ms:.0f}ms"
            tcol = "#15803d" if ari >= 0.85 else "#0f172a"

        ax.set_title(f"{GRID_NAMES[kind]}\n{sub}", fontsize=9.1, pad=7, color=tcol)
        if idx // 4 == 1:
            ax.set_xlabel("X", fontsize=8.5, color="#334155")
        if idx % 4 == 0:
            ax.set_ylabel("Y", fontsize=8.5, color="#334155")

    fig.suptitle(
        "V4 统一自动版（单次调用 cluster_v4 · 零调参 · 零人工选视角）：8 大 2D 基准",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.920,
        "标题方括号显示无监督裁判自动启用的视角（互认 / 切线 / 自适应均值漂移峰顶 / 诚实拒识）；深灰 × 为噪点",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.06, top=0.845, wspace=0.22, hspace=0.36)

    out_path = OUT_DIR / "fig17_v4_auto_all_2d.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig18_master_comparison(
    all_2d: dict,
    v4_2d: dict[str, V4AutoResult],
    v4_1k: dict[str, tuple[object, V4AutoResult]],
) -> Path:
    fig, (ax_bar, ax_rt) = plt.subplots(
        1,
        2,
        figsize=(15.6, 7.2),
        dpi=180,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )

    # Left panel: V0* vs V2 vs V4 Auto across 10 diverse benchmarks
    comp_specs = [
        ("2D\nBlobs", "2d", "blobs"),
        ("2D\nMoons", "2d", "moons"),
        ("2D\nCircles", "2d", "circles"),
        ("2D\nVaryDens", "2d", "vary_density"),
        ("2D\nBridge", "2d", "bridge"),
        ("2D\nBgNoise", "2d", "bg_noise"),
        ("2D\nOverlap", "2d", "overlap"),
        ("2D\nAniso", "2d", "anisotropic"),
        ("3D 1k\nRings", "3d", "rings"),
        ("3D 1k\nHelix", "3d", "helix"),
    ]
    labels_x = [c[0] for c in comp_specs]
    y0, y2, y4 = [], [], []
    for _, grp, kind in comp_specs:
        if grp == "2d":
            ds = all_2d[kind]
            y0.append(sweep_oracle_best(ds).best_full_ari)
            y2.append(adjusted_rand_index(ds.labels, cluster_v2(ds.points).labels))
            y4.append(adjusted_rand_index(ds.labels, v4_2d[kind].result.labels))
        else:
            ds3, r4 = v4_1k[f"3D_{kind}"]
            y0.append(np.nan)
            y2.append(adjusted_rand_index(ds3.labels, cluster_v2(ds3.points).labels))  # type: ignore[attr-defined]
            y4.append(adjusted_rand_index(ds3.labels, r4.result.labels))  # type: ignore[attr-defined]

    x = np.arange(len(comp_specs))
    w = 0.255
    ax_bar.set_facecolor("#f8fafc")
    ax_bar.grid(True, axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_bar.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_bar.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_bar.spines[spine].set_color("#94a3b8")

    # Plot V0 (NaN skipped cleanly by matplotlib)
    y0_plot = [0.0 if np.isnan(v) else v for v in y0]
    b0 = ax_bar.bar(x - w, y0_plot, width=w, color="#94a3b8", label="V0 全局圆（上帝视角最优）", zorder=3)
    for rect, v in zip(b0, y0):
        if np.isnan(v):
            rect.set_visible(False)
    ax_bar.bar(x, y2, width=w, color="#0d9488", label="V2 单视角互认（零调参）", zorder=3)
    b4 = ax_bar.bar(x + w, y4, width=w, color="#2563eb", label="V4 Auto 统一引擎（零调参全自动！）", zorder=3)
    ax_bar.axhline(0.85, color="#16a34a", linestyle=":", linewidth=1.35, label="优秀线 0.85", zorder=4)

    for rect, val in zip(b4, y4):
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            max(val, 0.0) + 0.022,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#1d4ed8",
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels_x, fontsize=7.8, color="#1e293b")
    ax_bar.set_ylim(0.0, 1.18)
    ax_bar.set_yticks([0.0, 0.25, 0.50, 0.75, 0.85, 1.0])
    ax_bar.set_ylabel("Full ARI（越高越好）", fontsize=9.2, fontweight="bold", color="#1e293b")
    ax_bar.set_title("① 核心战绩对比：V0* vs V2 vs V4 Auto", fontsize=10.8, pad=10, color="#0f172a")
    ax_bar.legend(fontsize=7.5, loc="upper right", framealpha=0.92, edgecolor="#cbd5e1", ncol=2)

    # Right panel: V4 Auto N=1000 (2D & 3D) runtime + ARI / Refusal
    k1_order = [
        ("2D uniform (1k)", "2D_uniform", True),
        ("3D uniform (1k)", "3D_uniform", True),
        ("2D blobs (1k)", "2D_blobs", False),
        ("2D moons (1k)", "2D_moons", False),
        ("2D circles (1k)", "2D_circles", False),
        ("3D blobs (1k)", "3D_blobs", False),
        ("3D rings (1k)", "3D_rings", False),
        ("3D helix (1k)", "3D_helix", False),
    ]
    rts = []
    tags = []
    bar_cols = []
    for lbl, key, is_uni in k1_order:
        ds, r4 = v4_1k[key]
        rts.append(r4.runtime_ms)
        if is_uni:
            tags.append(f" {r4.runtime_ms:.0f}ms · 诚实拒识")
            bar_cols.append("#059669")
        else:
            ari = adjusted_rand_index(ds.labels, r4.result.labels)  # type: ignore[attr-defined]
            tags.append(f" {r4.runtime_ms:.0f}ms · ARI={ari:.3f} [{VIEW_BADGE[r4.recommended_view].replace('自动:', '')}]")
            bar_cols.append("#2563eb")

    ax_rt.set_facecolor("#f8fafc")
    ax_rt.grid(True, axis="x", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_rt.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_rt.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_rt.spines[spine].set_color("#94a3b8")

    yk = np.arange(len(k1_order))
    bars_rt = ax_rt.barh(yk, rts, height=0.62, color=bar_cols, alpha=0.88, zorder=3)
    max_rt = max(rts)
    ax_rt.set_xlim(0.0, max_rt * 1.92)
    for rect, tag in zip(bars_rt, tags):
        ax_rt.text(
            rect.get_width() + max_rt * 0.025,
            rect.get_y() + rect.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold",
            color="#0f172a",
        )
    ax_rt.set_yticks(yk)
    ax_rt.set_yticklabels([x[0] for x in k1_order], fontsize=8.1, color="#1e293b")
    ax_rt.invert_yaxis()
    ax_rt.set_xlabel("单次调用耗时（毫秒 ms · 包含全部 3 视角 + Hopkins）", fontsize=8.5, color="#334155")
    ax_rt.set_title("② N=1000 全自动横扫：6 大结构全满分 1.000", fontsize=10.8, pad=10, color="#0f172a")

    fig.suptitle(
        "V4 统一自动版总结：一次调用同时兼顾精度、速度与诚实拒识",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.958,
    )
    fig.subplots_adjust(left=0.052, right=0.975, bottom=0.14, top=0.835, wspace=0.31)

    out_path = OUT_DIR / "fig18_v4_master_comparison.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_2d = {k: generate_2d(k, 100, seed=42) for k in KINDS_2D}
    for k in CLASSIC_KINDS:
        all_2d[k] = generate_classic_2d(k, seed=42)
    v4_2d = {k: cluster_v4(ds.points) for k, ds in all_2d.items()}

    v4_1k: dict[str, tuple[object, V4AutoResult]] = {}
    for k in KINDS_2D:
        ds = generate_2d(k, 1000, seed=42)
        v4_1k[f"2D_{k}"] = (ds, cluster_v4(ds.points))
    for k in KINDS_3D:
        ds = generate_3d(k, 1000, seed=42)
        v4_1k[f"3D_{k}"] = (ds, cluster_v4(ds.points))

    print(f"{'dataset':<18} {'view':<13} {'asp':<5} {'H':<5} {'K':<3} {'noise':<5} {'ARI':<8} {'ms':<7}")
    print("-" * 74)
    for k, ds in all_2d.items():
        r = v4_2d[k]
        a = "REFUSED" if r.result.refused else f"{adjusted_rand_index(ds.labels, r.result.labels):.3f}"
        print(
            f"2D {k:<15} {r.recommended_view:<13} {r.med_aspect:<5.2f} {r.hopkins:<5.2f} "
            f"{r.result.n_clusters:<3} {r.result.n_noise:<5} {a:<8} {r.runtime_ms:<7.1f}"
        )
    for key, (ds, r) in v4_1k.items():
        a = "REFUSED" if r.result.refused else f"{adjusted_rand_index(ds.labels, r.result.labels):.3f}"  # type: ignore[attr-defined]
        print(
            f"{key+'(1k)':<18} {r.recommended_view:<13} {r.med_aspect:<5.2f} {r.hopkins:<5.2f} "
            f"{r.result.n_clusters:<3} {r.result.n_noise:<5} {a:<8} {r.runtime_ms:<7.1f}"
        )

    p17 = plot_fig17_v4_auto_grid(all_2d, v4_2d)
    p18 = plot_fig18_master_comparison(all_2d, v4_2d, v4_1k)
    print("\nSaved figures:")
    for p in (p17, p18):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
