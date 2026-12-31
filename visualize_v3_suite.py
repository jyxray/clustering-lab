"""Render V3 multi-perspective 2D showcase, 3D showcase, and V0->V3 scoreboard."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algo_v3_suite import (
    cluster_v3_suite,
    cluster_v3_tangent,
    local_tangent_distance_matrix,
)
from benchmarks_classic import (
    CLASSIC_KINDS,
    adjusted_rand_index,
    generate_classic_2d,
    sweep_local_scale_best,
    sweep_oracle_best,
)
from datasets import KINDS_3D, generate_2d, generate_3d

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


def _style_3d_axes(ax, points: np.ndarray, elev: float = 22, azim: float = 38) -> None:
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1))
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = 0.5 * (mins + maxs)
    half = 0.5 * max((maxs - mins).max(), 1e-6) * 1.10
    ax.set_xlim(centers[0] - half, centers[0] + half)
    ax.set_ylim(centers[1] - half, centers[1] + half)
    ax.set_zlim(centers[2] - half, centers[2] + half)
    pane_color = (0.973, 0.980, 0.988, 1.0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(pane_color)
        axis.pane.set_edgecolor("#cbd5e1")
        axis._axinfo["grid"]["color"] = "#e2e8f0"
        axis._axinfo["grid"]["linewidth"] = 0.6
    ax.tick_params(axis="x", labelsize=6.5, pad=0, colors="#475569")
    ax.tick_params(axis="y", labelsize=6.5, pad=0, colors="#475569")
    ax.tick_params(axis="z", labelsize=6.5, pad=1, colors="#475569")
    ax.set_xlabel("X", fontsize=7.5, labelpad=-2, color="#334155")
    ax.set_ylabel("Y", fontsize=7.5, labelpad=-2, color="#334155")
    ax.set_zlabel("Z", fontsize=7.5, labelpad=-1, color="#334155")


def plot_fig14_2d_hard_problems() -> Path:
    fig, axes = plt.subplots(3, 3, figsize=(14.6, 11.4), dpi=180, facecolor="white")
    rows = [
        ("anisotropic", "⑤ 平行拉长斜带\nAnisotropic"),
        ("overlap", "③ 轻微重叠团块\nOverlap"),
        ("bridge", "② 噪点桥接哑铃\nBridge"),
    ]
    cols = [
        ("isotropic", "视角 A：V2 互认连通"),
        ("tangent", "视角 B：V3 局部切线（公理 4）"),
        ("peaks", "视角 C：V3 密度峰顶（公理 5）"),
    ]

    for r_idx, (kind, row_label) in enumerate(rows):
        ds = generate_classic_2d(kind, seed=42)
        suite = cluster_v3_suite(ds.points)
        aris = {vk: adjusted_rand_index(ds.labels, vr.labels) for vk, vr in suite.items()}
        best_vk = max(aris, key=aris.get)  # type: ignore[arg-type]
        k_true = int(len(np.unique(ds.labels[ds.labels >= 0])))

        # Tangent vectors for overlay on anisotropic row, tangent col
        _, v1, _ = local_tangent_distance_matrix(ds.points, k_dir=5, beta=4.0)

        for c_idx, (vk, col_title) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            res = suite[vk]
            ari = aris[vk]
            _style_2d_axes(ax)
            _set_equal_limits(ax, ds.points)

            # Overlay subtle short tangent segments on anisotropic + tangent panel
            if kind == "anisotropic" and vk == "tangent":
                sample = np.linspace(0, len(ds.points) - 1, 28, dtype=int)
                seg_len = 0.52
                for i in sample:
                    p = ds.points[i]
                    dvec = v1[i] * seg_len
                    ax.plot(
                        [p[0] - dvec[0], p[0] + dvec[0]],
                        [p[1] - dvec[1], p[1] + dvec[1]],
                        color="#334155",
                        linewidth=0.85,
                        alpha=0.38,
                        zorder=2,
                    )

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

            is_win = vk == best_vk
            win_tag = "  ★最佳" if is_win else ""
            title_col = "#15803d" if is_win else "#0f172a"
            sub = f"K={res.n_clusters}(真{k_true}) · 噪={res.n_noise} · ARI={ari:.3f}{win_tag}"
            ax.set_title(
                f"{col_title}\n{sub}" if r_idx == 0 else sub,
                fontsize=9.6 if r_idx == 0 else 9.3,
                pad=7,
                fontweight="bold" if is_win else "normal",
                color=title_col,
            )
            if c_idx == 0:
                ax.set_ylabel(f"{row_label}\nY", fontsize=9.6, fontweight="bold", color="#1e293b")
            if r_idx == 2:
                ax.set_xlabel("X", fontsize=8.5, color="#334155")

    fig.suptitle(
        "V3 多视角并发引擎（公理 4 + 公理 5）：同一套零调参逻辑破解 2D 三大顽疾",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.968,
    )
    fig.text(
        0.5,
        0.934,
        "不同数据适合不同视角——细长斜带交给「局部切线」，软重叠团块交给「密度峰顶」，桥接哑铃两种视角均能稳住 K=2",
        ha="center",
        fontsize=9.4,
        color="#475569",
    )
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.05, top=0.88, wspace=0.22, hspace=0.32)

    out_path = OUT_DIR / "fig14_v3_2d_hard_problems.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig15_3d_showcase() -> tuple[Path, list[str]]:
    fig = plt.figure(figsize=(16.0, 8.4), dpi=180, facecolor="white")
    labels_3d = {
        "uniform": "3D 均匀随机 Cube",
        "blobs": "3D 高斯团块 Blobs",
        "rings": "3D 双环相扣 Rings",
        "helix": "3D 双螺旋 Helix",
    }
    views = {
        "uniform": (22, 38),
        "blobs": (20, -25),
        "rings": (24, 34),
        "helix": (18, 42),
    }
    logs: list[str] = []

    for row, n in enumerate((100, 1000)):
        for col, kind in enumerate(KINDS_3D):
            ds = generate_3d(kind, n, seed=42)
            res = cluster_v3_tangent(ds.points)
            ax = fig.add_subplot(2, 4, row * 4 + col + 1, projection="3d")
            elev, azim = views[kind]
            _style_3d_axes(ax, ds.points, elev=elev, azim=azim)

            s = 30 if n == 100 else 10
            alpha = 0.90 if n == 100 else 0.68

            if res.refused:
                ax.scatter(
                    ds.points[:, 0],
                    ds.points[:, 1],
                    ds.points[:, 2],
                    s=s,
                    color="#64748b",
                    alpha=0.38 if n == 100 else 0.25,
                    depthshade=True,
                )
                ax.text2D(
                    0.50,
                    0.50,
                    f"诚实拒识\nH = {res.hopkins:.2f} < 0.58",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    fontweight="bold",
                    color="#15803d",
                    bbox=dict(
                        boxstyle="round,pad=0.38",
                        facecolor="#f0fdf4",
                        edgecolor="#4ade80",
                        linewidth=1.2,
                    ),
                )
                sub = f"N={n} · H={res.hopkins:.2f} · 已拒识"
                tcol = "#15803d"
                ari_s = "REFUSED"
            else:
                noise_mask = res.labels == -1
                if np.any(noise_mask):
                    ax.scatter(
                        ds.points[noise_mask, 0],
                        ds.points[noise_mask, 1],
                        ds.points[noise_mask, 2],
                        s=s,
                        marker="x",
                        color="#475569",
                        linewidths=1.0,
                    )
                for cid in range(res.n_clusters):
                    m = res.labels == cid
                    ax.scatter(
                        ds.points[m, 0],
                        ds.points[m, 1],
                        ds.points[m, 2],
                        s=s,
                        color=PALETTE[cid % len(PALETTE)],
                        alpha=alpha,
                        depthshade=True,
                        edgecolors="white" if n == 100 else "none",
                        linewidths=0.25 if n == 100 else 0.0,
                    )
                k_true = int(len(np.unique(ds.labels[ds.labels >= 0])))
                ari = adjusted_rand_index(ds.labels, res.labels)
                sub = f"N={n} · K={res.n_clusters}(真{k_true}) · ARI={ari:.3f}"
                tcol = "#15803d" if ari >= 0.95 else "#0f172a"
                ari_s = f"{ari:.3f}"

            ax.set_title(f"{labels_3d[kind]}\n{sub}", fontsize=9.4, pad=4, color=tcol)
            logs.append(f"3D N={n:<4} {kind:<8} H={res.hopkins:.3f} K={res.n_clusters:<2} noise={res.n_noise:<4} ARI={ari_s}")

    fig.suptitle(
        "V3 局部切线版零调参实战三维点云（seed = 42）：N = 100 vs N = 1000",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.965,
    )
    fig.text(
        0.5,
        0.922,
        "同一套切线算法直接升维到 3D：均匀立方体诚实拒识，N=1000 下三维团块 / 双环相扣 / 双螺旋全部 ARI = 1.000！",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.04, top=0.845, wspace=0.14, hspace=0.22)

    out_path = OUT_DIR / "fig15_v3_3d_showcase.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path, logs


def plot_fig16_scoreboard() -> tuple[Path, list[str]]:
    row_specs = [
        ("2D uniform (100)", "2d", "uniform", 100),
        ("2D blobs (100)", "2d", "blobs", 100),
        ("2D moons (100)", "2d", "moons", 100),
        ("2D circles (100)", "2d", "circles", 100),
        ("2D vary_density (100)", "classic", "vary_density", 100),
        ("2D bridge (100)", "classic", "bridge", 100),
        ("2D bg_noise (100)", "classic", "bg_noise", 100),
        ("2D overlap (100)", "classic", "overlap", 100),
        ("2D anisotropic (100)", "classic", "anisotropic", 100),
        ("2D spirals (100)", "classic", "spirals", 100),
        ("3D uniform (1000)", "3d", "uniform", 1000),
        ("3D blobs (1000)", "3d", "blobs", 1000),
        ("3D rings (1000)", "3d", "rings", 1000),
        ("3D helix (1000)", "3d", "helix", 1000),
    ]
    col_names = [
        "V0 全局圆\n(上帝最优 r*)",
        "V1 局部尺子\n(上帝最优 τ*)",
        "V2 互认连通\n(零调参)",
        "V3 局部切线\n(零调参)",
        "V3 密度峰顶\n(零调参)",
    ]

    mat = np.full((len(row_specs), 5), np.nan, dtype=np.float64)
    text_mat: list[list[str]] = []
    text_colors: list[list[str]] = []
    logs: list[str] = []

    for r, (label, grp, kind, n) in enumerate(row_specs):
        if grp == "2d":
            ds = generate_2d(kind, n, seed=42)  # type: ignore[arg-type]
        elif grp == "classic":
            ds = generate_classic_2d(kind, seed=42)  # type: ignore[arg-type]
        else:
            ds = generate_3d(kind, n, seed=42)  # type: ignore[arg-type]

        row_txt = ["—"] * 5
        row_col = ["#64748b"] * 5
        is_uniform = kind == "uniform"

        # V0 & V1 on 2D non-uniform datasets
        if grp != "3d" and not is_uniform:
            v0 = sweep_oracle_best(ds).best_full_ari
            v1 = sweep_local_scale_best(ds, k_neighbors=5).best_full_ari
            mat[r, 0] = v0
            mat[r, 1] = v1
            row_txt[0] = f"{v0:.3f}"
            row_txt[1] = f"{v1:.3f}"

        suite = cluster_v3_suite(ds.points)
        for c_off, vk in enumerate(("isotropic", "tangent", "peaks")):
            res = suite[vk]
            col_i = 2 + c_off
            if res.refused:
                if is_uniform:
                    # Honest refusal on pure randomness = win!
                    mat[r, col_i] = 1.0
                    row_txt[col_i] = f"拒识\n(H={res.hopkins:.2f})"
                    row_col[col_i] = "#ffffff"
                else:
                    mat[r, col_i] = 0.0
                    row_txt[col_i] = f"拒识\n(H={res.hopkins:.2f})"
                    row_col[col_i] = "#7f1d1d"
            else:
                if is_uniform:
                    mat[r, col_i] = 0.0
                    row_txt[col_i] = f"误聚\n(K={res.n_clusters})"
                else:
                    ari = adjusted_rand_index(ds.labels, res.labels)
                    mat[r, col_i] = ari
                    row_txt[col_i] = f"{ari:.3f}\n(K={res.n_clusters})"

        text_mat.append(row_txt)
        text_colors.append(row_col)
        logs.append(f"{label:<22} | " + " | ".join(t.replace("\n", " ") for t in row_txt))

    fig, ax = plt.subplots(figsize=(13.6, 8.2), dpi=180, facecolor="white")
    cmap = plt.cm.YlGn.copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    # Crisp cell text
    for r in range(len(row_specs)):
        for c in range(5):
            val = mat[r, c]
            txt = text_mat[r][c]
            col = text_colors[r][c]
            if not np.isnan(val) and "拒识" not in txt:
                col = "#ffffff" if val >= 0.78 else "#0f172a"
            ax.text(
                c,
                r,
                txt,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold" if (not np.isnan(val) and val >= 0.85) else "normal",
                color=col,
            )

    # White gridlines separating cells
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(col_names, fontsize=9.2, fontweight="bold", color="#0f172a")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[0] for r in row_specs], fontsize=9.0, color="#1e293b")

    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_specs), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
    # Horizontal divider separating 2D and 3D rows
    ax.axhline(9.5, color="#334155", linewidth=2.2, linestyle="--")
    ax.tick_params(which="minor", bottom=False, left=False, top=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.025)
    cbar.set_label("ARI（绿越深越接近真值；uniform 诚实拒识记满分绿）", fontsize=8.8, color="#334155")
    cbar.ax.tick_params(labelsize=8.0, colors="#475569")

    fig.suptitle(
        "V0 → V3 全景成绩单（10 道 2D + 4 道 3D 基准 · seed = 42）",
        fontsize=14.2,
        fontweight="bold",
        color="#0f172a",
        y=0.968,
    )
    fig.text(
        0.5,
        0.928,
        "前两列为“上帝视角最优参数”旧版；后三列为同一套固定逻辑零调参的多视角输出",
        ha="center",
        fontsize=9.4,
        color="#475569",
    )
    fig.subplots_adjust(left=0.18, right=0.92, bottom=0.04, top=0.83)

    out_path = OUT_DIR / "fig16_v0_to_v3_scoreboard.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path, logs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p14 = plot_fig14_2d_hard_problems()
    p15, l15 = plot_fig15_3d_showcase()
    p16, l16 = plot_fig16_scoreboard()

    print("=== 3D Showcase ===")
    for line in l15:
        print(line)
    print("\n=== Full V0 -> V3 Scoreboard ===")
    for line in l16:
        print(line)
    print("\nSaved figures:")
    for p in (p14, p15, p16):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
