"""Leak-free procedural 2D point-cloud generator and multi-scale visual rasterizer for CNN clustering."""

from __future__ import annotations

import numpy as np

GRID_SIZE = 64
NORM_SPAN = 0.82  # points map cleanly inside [-0.82, +0.82]^2 leaving margin around edges


def _make_coord_grid(grid_size: int = GRID_SIZE) -> tuple[np.ndarray, np.ndarray]:
    coords = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    return xx, yy


_GRID_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_grid(grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if grid_size not in _GRID_CACHE:
        xx, yy = _make_coord_grid(grid_size)
        pix = np.arange(grid_size, dtype=np.float32)
        _GRID_CACHE[grid_size] = (xx, yy, pix)
    return _GRID_CACHE[grid_size]


def points_to_visual_tensor(
    points: np.ndarray,
    grid_size: int = GRID_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 2D point cloud (N, 2) into a scale/translation-invariant (5, H, W) tensor.

    Channels:
      0: sharp Gaussian splat (sigma = 0.75 px), max-normalized
      1: medium density (sigma = 2.0 px), max-normalized
      2: wide envelope (sigma = 4.5 px), max-normalized
      3: CoordConv X in [-1, 1]
      4: CoordConv Y in [-1, 1]

    Also returns ``norm_xy`` of shape (N, 2) in [-0.82, +0.82] directly compatible
    with ``torch.nn.functional.grid_sample(..., align_corners=True)``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected 2D points shape (N, 2), got {pts.shape}")
    n = len(pts)
    xx, yy, pix = _get_grid(grid_size)

    if n == 0:
        img = np.zeros((5, grid_size, grid_size), dtype=np.float32)
        img[3] = xx
        img[4] = yy
        return img, np.empty((0, 2), dtype=np.float32)

    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = float(max(maxs[0] - mins[0], maxs[1] - mins[1], 1e-6))
    norm_xy = ((pts - center) * (2.0 * NORM_SPAN / span)).astype(np.float32)

    # Convert normalized [-1, 1] coordinates to continuous pixel coords [0, grid_size-1]
    px = (norm_xy[:, 0] + 1.0) * (0.5 * (grid_size - 1))
    py = (norm_xy[:, 1] + 1.0) * (0.5 * (grid_size - 1))

    # Separable Gaussian splatting: (N, H) and (N, W) -> sum_i exp_y[i, y] * exp_x[i, x]
    dx = px[:, None] - pix[None, :]
    dy = py[:, None] - pix[None, :]

    img = np.zeros((5, grid_size, grid_size), dtype=np.float32)
    for ch, sigma in enumerate((0.65, 1.6, 4.0)):
        inv_2s2 = np.float32(0.5 / (sigma * sigma))
        gx = np.exp(-(dx * dx) * inv_2s2)
        gy = np.exp(-(dy * dy) * inv_2s2)
        field = gy.T @ gx  # (H, W)
        mx = float(field.max())
        if mx > 1e-12:
            field /= mx
        img[ch] = field

    img[3] = xx
    img[4] = yy
    return img, norm_xy


def _random_rotate_scale_shift(rng: np.random.Generator, pts: np.ndarray) -> np.ndarray:
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    scale = float(rng.uniform(0.5, 4.0))
    shift = rng.uniform(-10.0, 10.0, size=2)
    return (pts @ rot.T) * scale + shift


def _sample_counts(rng: np.random.Generator, total: int, k: int) -> list[int]:
    props = rng.uniform(0.7, 1.35, size=k)
    props /= props.sum()
    counts = np.maximum(8, np.round(props * total).astype(int))
    diff = total - int(counts.sum())
    counts[0] = max(8, counts[0] + diff)
    return counts.tolist()


def _sample_blobs(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    k = int(rng.integers(2, 6))
    total = int(rng.integers(75, 160))
    mode = float(rng.random())

    # Mix of varying-density, genuinely tightly overlapping, and clean well-separated blobs
    if 0.35 <= mode < 0.72:
        n_noise = 0  # pure overlapping Gaussians without background clutter
        n_core = total
        counts = _sample_counts(rng, n_core, k)
        std = float(rng.uniform(0.75, 1.08))
        centers: list[np.ndarray] = [np.array([0.0, 0.0], dtype=np.float64)]
        stds: list[float] = [std]
        for _ in range(1, k):
            placed = False
            for _ in range(40):
                base = centers[int(rng.integers(0, len(centers)))]
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                dist = float(rng.uniform(2.3, 3.3)) * std
                cand = base + dist * np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
                if all(np.linalg.norm(cand - c_prev) >= 2.0 * std for c_prev in centers):
                    centers.append(cand)
                    stds.append(std)
                    placed = True
                    break
            if not placed:
                ang = 2.0 * np.pi * len(centers) / k
                centers.append(2.7 * std * np.array([np.cos(ang), np.sin(ang)], dtype=np.float64))
                stds.append(std)
    else:
        noise_frac = float(rng.uniform(0.08, 0.28)) if rng.random() < 0.60 else 0.0
        n_noise = int(round(total * noise_frac))
        n_core = max(k * 10, total - n_noise)
        counts = _sample_counts(rng, n_core, k)
        centers = []
        stds = []
        for i in range(k):
            if mode < 0.35:
                std = float(rng.uniform(0.20, 1.45))  # varying density
                min_factor = 2.2
            else:
                std = float(rng.uniform(0.42, 0.78))  # clean well-separated
                min_factor = 2.8

            placed = False
            for _ in range(80):
                cand = rng.uniform(0.0, 9.0, size=2)
                ok = True
                for c_prev, s_prev in zip(centers, stds):
                    if np.linalg.norm(cand - c_prev) < min_factor * (std + s_prev):
                        ok = False
                        break
                if ok:
                    centers.append(cand)
                    stds.append(std)
                    placed = True
                    break
            if not placed:
                ang = 2.0 * np.pi * i / k
                centers.append(np.array([4.5 + 3.2 * np.cos(ang), 4.5 + 3.2 * np.sin(ang)]))
                stds.append(float(rng.uniform(0.4, 0.8)))

    pts_list = [
        rng.normal(loc=c, scale=s, size=(cnt, 2))
        for c, s, cnt in zip(centers, stds, counts)
    ]
    lbl_list = [np.full(cnt, i, dtype=np.int64) for i, cnt in enumerate(counts)]

    pts = np.vstack(pts_list)
    lbl = np.concatenate(lbl_list)
    if n_noise > 0:
        lo = pts.min(axis=0) - 0.8
        hi = pts.max(axis=0) + 0.8
        bg = rng.uniform(lo, hi, size=(n_noise, 2))
        pts = np.vstack([pts, bg])
        lbl = np.concatenate([lbl, np.full(n_noise, -1, dtype=np.int64)])
    return pts, lbl, 1


def _sample_bridge(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    k = int(rng.integers(2, 4))
    n_bridge = int(rng.integers(3, 8))
    n_core = int(rng.integers(80, 145))
    counts = _sample_counts(rng, n_core, k)
    std = float(rng.uniform(0.55, 0.80))
    gap = float(rng.uniform(4.8, 6.4))

    centers = [np.array([0.0, 0.0]), np.array([gap, 0.0])]
    if k == 3:
        centers.append(np.array([0.5 * gap, gap * float(rng.uniform(0.75, 0.95))]))

    pts_list = [rng.normal(loc=c, scale=std, size=(cnt, 2)) for c, cnt in zip(centers, counts)]
    lbl_list = [np.full(cnt, i, dtype=np.int64) for i, cnt in enumerate(counts)]

    # Bridge stepping stones between cluster 0 and 1
    xs = np.linspace(1.7 * std, gap - 1.7 * std, n_bridge)
    ys = rng.normal(0.0, 0.12, size=n_bridge)
    br = np.column_stack([xs, ys])
    pts_list.append(br)
    lbl_list.append(np.full(n_bridge, -1, dtype=np.int64))
    return np.vstack(pts_list), np.concatenate(lbl_list), 1


def _sample_moons(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    total = int(rng.integers(80, 155))
    n0 = total // 2
    n1 = total - n0
    span = float(rng.uniform(0.88 * np.pi, 1.10 * np.pi))
    t0 = rng.uniform(0.0, span, size=n0)
    t1 = rng.uniform(0.0, span, size=n1)
    shift_x = float(rng.uniform(0.80, 1.20))
    shift_y = float(rng.uniform(0.32, 0.68))
    noise_std = float(rng.uniform(0.05, 0.11))

    m0 = np.column_stack([np.cos(t0), np.sin(t0)])
    m1 = np.column_stack([shift_x - np.cos(t1), 1.0 - np.sin(t1) - shift_y])
    pts = np.vstack([m0, m1]) + rng.normal(0.0, noise_std, size=(total, 2))
    lbl = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])

    if rng.random() < 0.35:
        n_bg = int(rng.integers(2, 10))
        bg = rng.uniform(pts.min(0) - 0.3, pts.max(0) + 0.3, size=(n_bg, 2))
        pts = np.vstack([pts, bg])
        lbl = np.concatenate([lbl, np.full(n_bg, -1, dtype=np.int64)])
    return pts, lbl, 1


def _sample_circles(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    k = 3 if rng.random() < 0.25 else 2
    total = int(rng.integers(80, 160))
    counts = _sample_counts(rng, total, k)
    r_base = 1.0
    radii = [r_base]
    for _ in range(1, k):
        radii.append(radii[-1] * float(rng.uniform(1.85, 2.85)))
    noise_std = float(rng.uniform(0.06, 0.14))

    pts_list = []
    lbl_list = []
    for i, (rad, cnt) in enumerate(zip(radii, counts)):
        ang = rng.uniform(0.0, 2.0 * np.pi, size=cnt)
        pts_list.append(np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]))
        lbl_list.append(np.full(cnt, i, dtype=np.int64))
    pts = np.vstack(pts_list) + rng.normal(0.0, noise_std, size=(total, 2))
    lbl = np.concatenate(lbl_list)

    if rng.random() < 0.30:
        n_bg = int(rng.integers(2, 10))
        bg = rng.uniform(pts.min(0) - 0.3, pts.max(0) + 0.3, size=(n_bg, 2))
        pts = np.vstack([pts, bg])
        lbl = np.concatenate([lbl, np.full(n_bg, -1, dtype=np.int64)])
    return pts, lbl, 1


def _sample_bars(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    k = int(rng.integers(2, 5))
    total = int(rng.integers(80, 160))
    counts = _sample_counts(rng, total, k)
    length_std = float(rng.uniform(1.7, 2.8))
    width_std = float(rng.uniform(0.10, 0.22))
    sep = float(rng.uniform(0.85, 1.45))

    pts_list = []
    lbl_list = []
    for i, cnt in enumerate(counts):
        y_off = (i - 0.5 * (k - 1)) * sep
        bar = np.column_stack(
            [
                rng.normal(0.0, length_std, size=cnt),
                rng.normal(y_off, width_std, size=cnt),
            ]
        )
        pts_list.append(bar)
        lbl_list.append(np.full(cnt, i, dtype=np.int64))
    pts = np.vstack(pts_list)
    lbl = np.concatenate(lbl_list)
    return pts, lbl, 1


def _sample_spirals(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    total = int(rng.integers(84, 165))
    n0 = total // 2
    n1 = total - n0
    turns = float(rng.uniform(1.15, 2.05))
    t_start = float(rng.uniform(0.35, 0.85))
    t_end = t_start + turns * 2.0 * np.pi
    chirality = 1.0 if rng.random() < 0.5 else -1.0
    rate = float(rng.uniform(0.28, 0.44))
    jitter = float(rng.uniform(0.06, 0.17))

    # Mix evenly spaced & slightly jittered sampling along each spiral arm
    t0 = np.linspace(t_start, t_end, n0) + rng.normal(0.0, 0.08, size=n0)
    t1 = np.linspace(t_start, t_end, n1) + rng.normal(0.0, 0.08, size=n1)
    s0 = np.column_stack([rate * t0 * np.cos(chirality * t0), rate * t0 * np.sin(chirality * t0)])
    s1 = np.column_stack([-rate * t1 * np.cos(chirality * t1), -rate * t1 * np.sin(chirality * t1)])
    pts = np.vstack([s0, s1]) + rng.normal(0.0, jitter, size=(total, 2))
    lbl = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    return pts, lbl, 1


def _sample_uniform(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    n = int(rng.integers(75, 165))
    aspect = float(rng.uniform(0.65, 1.55))
    pts = np.column_stack(
        [
            rng.uniform(0.0, 10.0 * aspect, size=n),
            rng.uniform(0.0, 10.0, size=n),
        ]
    )
    lbl = np.full(n, -1, dtype=np.int64)
    return pts, lbl, 0


def sample_synthetic_cloud(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate a single random, leak-free 2D point cloud for training the visual CNN.

    Returns ``(points (N, 2), labels (N,), is_clusterable (0 or 1))``.
    """
    u = float(rng.random())
    if u < 0.24:
        pts, lbl, cl = _sample_blobs(rng)
    elif u < 0.33:
        pts, lbl, cl = _sample_bridge(rng)
    elif u < 0.44:
        pts, lbl, cl = _sample_moons(rng)
    elif u < 0.55:
        pts, lbl, cl = _sample_circles(rng)
    elif u < 0.68:
        pts, lbl, cl = _sample_bars(rng)
    elif u < 0.88:
        pts, lbl, cl = _sample_spirals(rng)
    else:
        pts, lbl, cl = _sample_uniform(rng)

    pts = _random_rotate_scale_shift(rng, pts)
    perm = rng.permutation(len(pts))
    return pts[perm].astype(np.float64), lbl[perm].astype(np.int64), cl
