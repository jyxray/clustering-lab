"""Render reproducible 2D/3D point-cloud preview charts and print checksum table."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datasets import (
    KINDS_2D,
    KINDS_3D,
    Dataset,
    dataset_checksum,
    generate_2d,
    generate_3d,
)

# Configure Chinese font rendering cleanly on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent / "outputs"

LABELS_2D = {
    "uniform": "均匀随机 Uniform",
    "blobs": "高斯团块 Blobs",
    "moons": "双月牙 Moons",
    "circles": "同心圆 Circles",
}

LABELS_3D = {
    "uniform": "3D 均匀随机 Cube",
    "blobs": "3D 高斯团块 Blobs",
    "rings": "3D 双环相扣 Rings",
    "helix": "3D 双螺旋 Helix",
}


def _style_2d_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#f8fafc")
    ax.grid(True, color="#e2e8f0", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#94a3b8")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(labelsize=8, colors="#475569")
    ax.set_aspect("equal", adjustable="box")


def _set_equal_2d_limits(ax: plt.Axes, points: np.ndarray, pad_ratio: float = 0.12) -> None:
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
    # Set equal-ish bounding cube so geometry isn't skewed
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = 0.5 * (mins + maxs)
    half = 0.5 * max((maxs - mins).max(), 1e-6) * 1.10
    ax.set_xlim(centers[0] - half, centers[0] + half)
    ax.set_ylim(centers[1] - half, centers[1] + half)
    ax.set_zlim(centers[2] - half, centers[2] + half)

    pane_color = (0.973, 0.980, 0.988, 1.0)  # #f8fafc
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


def _fmt_coord(pt: np.ndarray) -> str:
    return "(" + ", ".join(f"{v:.3f}" for v in pt) + ")"


def plot_2d_grid(records: list[Dataset]) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 7.6), dpi=180, facecolor="white")
    sizes = (100, 1000)

    for row, n in enumerate(sizes):
        for col, kind in enumerate(KINDS_2D):
            ds = generate_2d(kind, n, seed=42)
            records.append(ds)
            ax = axes[row, col]
            _style_2d_axes(ax)
            _set_equal_2d_limits(ax, ds.points)

            if n == 100:
                ax.scatter(
                    ds.points[:, 0],
                    ds.points[:, 1],
                    s=30,
                    alpha=0.85,
                    color="#2563eb",
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                )
            else:
                ax.scatter(
                    ds.points[:, 0],
                    ds.points[:, 1],
                    s=10,
                    alpha=0.55,
                    color="#2563eb",
                    edgecolors="none",
                    zorder=3,
                )

            sha = dataset_checksum(ds.points)
            ax.set_title(
                f"{LABELS_2D[kind]}\nN={n} · sha256:{sha}",
                fontsize=9.5,
                pad=8,
                color="#0f172a",
            )
            if col == 0:
                ax.set_ylabel(f"N = {n}\nY", fontsize=10, fontweight="bold", color="#1e293b")
            else:
                ax.set_ylabel("")
            if row == 1:
                ax.set_xlabel("X", fontsize=8.5, color="#334155")

    fig.suptitle(
        "二维点集基准（固定随机种子 seed = 42）：N = 100 vs N = 1000",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    fig.text(
        0.5,
        0.915,
        "所有点为未聚类原始样本（统一蓝色），每个子图标题附前 8 位坐标 SHA-256 校验码用于复现验证",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.075, top=0.85, wspace=0.22, hspace=0.32)

    out_path = OUT_DIR / "fig1_2d_seed42_100_vs_1000.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_3d_grid(records: list[Dataset]) -> Path:
    fig = plt.figure(figsize=(16.0, 8.2), dpi=180, facecolor="white")
    sizes = (100, 1000)

    for row, n in enumerate(sizes):
        for col, kind in enumerate(KINDS_3D):
            ds = generate_3d(kind, n, seed=42)
            records.append(ds)
            idx = row * 4 + col + 1
            ax = fig.add_subplot(2, 4, idx, projection="3d")

            if kind == "rings":
                elev, azim = 24, 34
            elif kind == "helix":
                elev, azim = 18, 42
            elif kind == "blobs":
                elev, azim = 20, -25
            else:
                elev, azim = 22, 38
            _style_3d_axes(ax, ds.points, elev=elev, azim=azim)

            s = 28 if n == 100 else 9
            alpha = 0.90 if n == 100 else 0.60
            ax.scatter(
                ds.points[:, 0],
                ds.points[:, 1],
                ds.points[:, 2],
                c=ds.points[:, 2],
                cmap="viridis",
                s=s,
                alpha=alpha,
                depthshade=True,
                edgecolors="white" if n == 100 else "none",
                linewidths=0.25 if n == 100 else 0.0,
            )

            sha = dataset_checksum(ds.points)
            ax.set_title(
                f"{LABELS_3D[kind]}\nN={n} · sha256:{sha}",
                fontsize=9.5,
                pad=4,
                color="#0f172a",
            )

    fig.suptitle(
        "三维点集基准（固定随机种子 seed = 42）：N = 100 vs N = 1000",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.965,
    )
    fig.text(
        0.5,
        0.925,
        "颜色仅表示 Z 轴高度辅助立体感知，尚未做聚类标注 · 附前 8 位坐标 SHA-256 校验码",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.04, top=0.84, wspace=0.14, hspace=0.22)

    out_path = OUT_DIR / "fig2_3d_seed42_100_vs_1000.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def plot_seed_comparison(records: list[Dataset]) -> Path:
    fig = plt.figure(figsize=(10.6, 9.2), dpi=180, facecolor="white")
    seeds = (42, 2027)

    # Top row: 2D blobs comparison
    for col, seed in enumerate(seeds):
        ds = generate_2d("blobs", 100, seed=seed)
        records.append(ds)
        ax = fig.add_subplot(2, 2, col + 1)
        _style_2d_axes(ax)
        _set_equal_2d_limits(ax, ds.points)
        color = "#2563eb" if seed == 42 else "#0d9488"
        ax.scatter(
            ds.points[:, 0],
            ds.points[:, 1],
            s=36,
            alpha=0.86,
            color=color,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
        sha = dataset_checksum(ds.points)
        ax.set_title(
            f"2D 高斯团块 Blobs · seed={seed}\nN=100 · sha256:{sha}",
            fontsize=10.5,
            pad=8,
            color="#0f172a",
        )
        ax.set_xlabel("X", fontsize=8.5, color="#334155")
        ax.set_ylabel("Y" if col == 0 else "", fontsize=8.5, color="#334155")

    # Bottom row: 3D rings comparison
    for col, seed in enumerate(seeds):
        ds = generate_3d("rings", 100, seed=seed)
        records.append(ds)
        ax = fig.add_subplot(2, 2, 3 + col, projection="3d")
        _style_3d_axes(ax, ds.points, elev=24, azim=34)
        cmap = "viridis" if seed == 42 else "plasma"
        ax.scatter(
            ds.points[:, 0],
            ds.points[:, 1],
            ds.points[:, 2],
            c=ds.points[:, 2],
            cmap=cmap,
            s=34,
            alpha=0.90,
            depthshade=True,
            edgecolors="white",
            linewidths=0.25,
        )
        sha = dataset_checksum(ds.points)
        ax.set_title(
            f"3D 双环相扣 Rings · seed={seed}\nN=100 · sha256:{sha}",
            fontsize=10.5,
            pad=4,
            color="#0f172a",
        )

    fig.suptitle(
        "随机种子可复现性对比（N = 100）：seed = 42 vs seed = 2027",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.968,
    )
    fig.text(
        0.5,
        0.930,
        "相同种子每次生成完全相同的坐标与校验码；更换种子则得到全新采样但保留整体分布几何（3D 颜色仅表示 Z 轴高度）",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.04, top=0.84, wspace=0.20, hspace=0.36)

    out_path = OUT_DIR / "fig3_seed_comparison.png"
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    return out_path


def print_table(records: list[Dataset]) -> None:
    header = f"{'dim':<4} {'kind':<9} {'n_samples':<10} {'seed':<6} {'checksum':<10} first_point"
    print(header)
    print("-" * 78)
    for ds in records:
        print(
            f"{ds.dim:<4} {ds.name:<9} {ds.n_samples:<10} {ds.seed:<6} "
            f"{dataset_checksum(ds.points):<10} {_fmt_coord(ds.points[0])}"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[Dataset] = []
    paths = [
        plot_2d_grid(records),
        plot_3d_grid(records),
        plot_seed_comparison(records),
    ]
    print_table(records)
    print("\nSaved figures:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
