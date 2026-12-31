"""Render diagnostic stress-test figures on 6 classic 100-point 2D clustering problems."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks_classic import (
    CLASSIC_KINDS,
    SweepResult,
    generate_classic_2d,
    sweep_oracle_best,
)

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
    "vary_density": ("① 不同密度团块 (Varying Density)", "全局单半径顾此失彼"),
    "bridge": ("② 噪点桥接哑铃 (Bridge / Chaining)", "5 个桥点触发断崖粘连"),
    "overlap": ("③ 轻微重叠团块 (Overlapping Blobs)", "无空隙时连通法无法切峰"),
    "bg_noise": ("④ 均匀背景噪声 (Background Noise)", "缺少噪声丢弃机制"),
    "anisotropic": ("⑤ 平行拉长斜带 (Anisotropic Ellipses)", "圆形搜索看不懂方向"),
    "spirals": ("⑥ 稀疏双螺旋 (Two Spirals)", "低密高曲率导致跨臂乱连"),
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


def _true_cluster_count(labels: np.ndarray) -> int:
    return int(len(np.unique(labels[labels >= 0])))


def _plot_clustered_points(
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


def plot_fig7_ground_truth(datasets: dict) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2), dpi=180, facecolor="white")

    for idx, kind in enumerate(CLASSIC_KINDS):
        ds = datasets[kind]
        ax = axes[idx // 3, idx % 3]
        _style_2d_axes(ax)
        _set_equal_limits(ax, ds.points)

        for cid in sorted(np.unique(ds.labels[ds.labels >= 0])):
            m = ds.labels == cid
            ax.scatter(
                ds.points[m, 0],
                ds.points[m, 1],
                s=36,
                color=PALETTE[int(cid) % len(PALETTE)],
                alpha=0.88,
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )

        noise_mask = ds.labels == -1
        if np.any(noise_mask):
            ax.scatter(
                ds.points[noise_mask, 0],
                ds.points[noise_mask, 1],
                s=38,
                marker="x",
                color="#475569",
                linewidths=1.45,
                zorder=4,
                label=f"噪点/桥点 ({int(noise_mask.sum())})",
            )
            ax.legend(fontsize=7.6, loc="upper right", framealpha=0.90, edgecolor="#cbd5e1")

        title, trap = TITLES[kind]
        k_true = _true_cluster_count(ds.labels)
        noise_n = int(noise_mask.sum())
        sub = f"真值主簇 K={k_true}" + (f" · 噪点={noise_n}" if noise_n else "") + f" · {trap}"
        ax.set_title(f"{title}\n{sub}", fontsize=9.8, pad=8, color="#0f172a")
        ax.set_xlabel("X", fontsize=8.5, color="#334155")
        if idx % 3 == 0:
            ax.set_ylabel("Y", fontsize=8.5, color="#334155")

    fig.suptitle(
        "6 个经典 100 点聚类试金石（真值 Ground Truth · seed = 42）",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.922,
        "彩色圆点为真实簇归属；深灰 × 为真实背景噪点或桥接干扰点——这些结构都是人眼一眼能分辨的经典难题",
        ha="center",
        fontsize=9.4,
        color="#475569",
    )
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.06, top=0.855, wspace=0.22, hspace=0.34)

    out_path = OUT_DIR / "fig7_classic_6_ground_truth.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig8_oracle_best(datasets: dict, sweeps: dict[str, SweepResult]) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2), dpi=180, facecolor="white")

    for idx, kind in enumerate(CLASSIC_KINDS):
        ds = datasets[kind]
        sw = sweeps[kind]
        ax = axes[idx // 3, idx % 3]
        _style_2d_axes(ax)
        _set_equal_limits(ax, ds.points)

        _plot_clustered_points(ax, ds.points, sw.best_labels, min_major_size=3)

        # Annotate bridge cliff directly inside empty space of panel
        if kind == "bridge":
            after = (sw.radii > sw.best_radius) & (sw.full_aris < 0.05)
            if np.any(after):
                r_cliff = float(sw.radii[after][0])
                ari_cliff = float(sw.full_aris[after][0])
                ax.text(
                    0.50,
                    0.06,
                    f"r 仅增至 {r_cliff:.2f} 即塌至 ARI={abs(ari_cliff):.2f}！",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#b91c1c",
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="#fef2f2",
                        edgecolor="#fca5a5",
                        linewidth=0.9,
                    ),
                    zorder=5,
                )

        title, _ = TITLES[kind]
        k_true = _true_cluster_count(ds.labels)
        sub = f"r*={sw.best_radius:.2f} · K={sw.best_k} (真值 {k_true}) · 最高 ARI={sw.best_full_ari:.3f}"
        ax.set_title(f"{title}\n{sub}", fontsize=9.8, pad=8, color="#0f172a")
        ax.set_xlabel("X", fontsize=8.5, color="#334155")
        if idx % 3 == 0:
            ax.set_ylabel("Y", fontsize=8.5, color="#334155")

    fig.suptitle(
        "你的算法在“上帝视角最佳半径 r*”下的上限表现（N = 100 · seed = 42）",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.922,
        "即使事先偷看答案挑出全扫描里 ARI 最高的半径 r*，灰色小点为点数 < 3 的碎片，彩色为点数 ≥ 3 的主簇",
        ha="center",
        fontsize=9.4,
        color="#475569",
    )
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.06, top=0.855, wspace=0.22, hspace=0.34)

    out_path = OUT_DIR / "fig8_user_algo_oracle_best_on_6.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig9_ari_curves(datasets: dict, sweeps: dict[str, SweepResult]) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.0), dpi=180, facecolor="white")

    for idx, kind in enumerate(CLASSIC_KINDS):
        ds = datasets[kind]
        sw = sweeps[kind]
        ax = axes[idx // 3, idx % 3]
        ax.set_facecolor("#f8fafc")
        ax.grid(True, color="#e2e8f0", linewidth=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_color("#2563eb")
        ax.spines["bottom"].set_color("#94a3b8")

        # Reference ideal line
        ax.axhline(0.85, color="#16a34a", linestyle=":", linewidth=1.15, alpha=0.85, label="理想线 0.85")

        # Bridge cliff highlight zone
        if kind == "bridge":
            after = (sw.radii > sw.best_radius) & (sw.full_aris < 0.05)
            if np.any(after):
                r_cliff = float(sw.radii[after][0])
                ax.axvspan(
                    sw.best_radius,
                    r_cliff,
                    color="#dc2626",
                    alpha=0.14,
                    label="桥接断崖",
                )

        # Left axis: Full ARI
        l1 = ax.plot(
            sw.radii,
            sw.full_aris,
            color="#2563eb",
            linewidth=2.0,
            label="Full ARI",
            zorder=3,
        )
        # Peak star
        ax.scatter(
            [sw.best_radius],
            [sw.best_full_ari],
            marker="*",
            s=110,
            color="#dc2626",
            edgecolors="white",
            linewidths=0.4,
            zorder=5,
            label=f"峰值 r*={sw.best_radius:.2f}",
        )

        ax.set_ylim(-0.08, 1.12)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 0.85, 1.0])
        ax.tick_params(axis="y", labelsize=7.5, colors="#1e3a8a")
        ax.tick_params(axis="x", labelsize=7.5, colors="#475569")
        ax.set_xlabel("扩散半径 r", fontsize=8.4, color="#334155")
        if idx % 3 == 0:
            ax.set_ylabel("Full ARI", fontsize=8.8, fontweight="bold", color="#2563eb")

        # Right twin axis: Cluster count K (log scale)
        ax_k = ax.twinx()
        ax_k.spines["top"].set_visible(False)
        ax_k.spines["left"].set_visible(False)
        ax_k.spines["right"].set_color("#64748b")
        ax_k.spines["right"].set_linestyle("--")
        l2 = ax_k.step(
            sw.radii,
            sw.k_counts,
            where="post",
            color="#64748b",
            linestyle="--",
            linewidth=1.35,
            alpha=0.85,
            label="簇数 K",
            zorder=2,
        )
        ax_k.set_yscale("log")
        ax_k.set_ylim(0.85, 130)
        ax_k.set_yticks([1, 2, 3, 5, 10, 30, 100])
        ax_k.set_yticklabels(["1", "2", "3", "5", "10", "30", "100"], fontsize=7.0, color="#64748b")
        if idx % 3 == 2:
            ax_k.set_ylabel("簇数 K（对数）", fontsize=8.2, color="#64748b")

        # Combined legend cleanly placed
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax_k.get_legend_handles_labels()
        loc = "upper right" if kind != "vary_density" else "upper right"
        ax.legend(
            handles1 + handles2,
            labels1 + labels2,
            fontsize=6.5,
            loc=loc,
            framealpha=0.88,
            edgecolor="#cbd5e1",
        )

        title, trap = TITLES[kind]
        k_true = _true_cluster_count(ds.labels)
        sub = f"最高 ARI={sw.best_full_ari:.3f} (K={sw.best_k} / 真值{k_true}) · {trap}"
        ax.set_title(f"{title}\n{sub}", fontsize=9.2, pad=8, color="#0f172a")

    fig.suptitle(
        "6 大经典难题上的半径敏感度诊断：Full ARI（蓝实线）vs 簇数 K（灰虚线）",
        fontsize=13.8,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.922,
        "红星标出全扫描最高 ARI；绿点线为 0.85 理想参考线——多条曲线从未触及理想线，桥接问题则出现垂直断崖",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.07, top=0.85, wspace=0.36, hspace=0.38)

    out_path = OUT_DIR / "fig9_ari_vs_radius_curves.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def print_summary(datasets: dict, sweeps: dict[str, SweepResult]) -> None:
    print(f"{'kind':<14} {'K_true':<7} {'best_r':<8} {'best_K':<7} {'full_ARI':<9} {'valid_ARI':<9}")
    print("-" * 62)
    for kind in CLASSIC_KINDS:
        ds = datasets[kind]
        sw = sweeps[kind]
        k_true = _true_cluster_count(ds.labels)
        print(
            f"{kind:<14} {k_true:<7} {sw.best_radius:<8.3f} {sw.best_k:<7} "
            f"{sw.best_full_ari:<9.3f} {sw.best_valid_ari:<9.3f}"
        )

    br = sweeps["bridge"]
    print("\n[Bridge cliff detail]")
    near = (br.radii >= br.best_radius - 0.15) & (br.radii <= br.best_radius + 0.25)
    for r, k, fa, va in zip(br.radii[near], br.k_counts[near], br.full_aris[near], br.valid_aris[near]):
        mark = "  <-- peak" if abs(r - br.best_radius) < 1e-9 else ""
        print(f"  r={r:.3f}  K={k:<3}  full_ARI={fa:+.3f}  valid_ARI={va:+.3f}{mark}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {kind: generate_classic_2d(kind, seed=42) for kind in CLASSIC_KINDS}
    sweeps = {kind: sweep_oracle_best(datasets[kind]) for kind in CLASSIC_KINDS}

    p7 = plot_fig7_ground_truth(datasets)
    p8 = plot_fig8_oracle_best(datasets, sweeps)
    p9 = plot_fig9_ari_curves(datasets, sweeps)

    print_summary(datasets, sweeps)
    print("\nSaved figures:")
    for p in (p7, p8, p9):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
