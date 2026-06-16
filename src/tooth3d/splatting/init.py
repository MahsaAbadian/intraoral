"""
Initial Gaussian cloud strategies.

Each strategy produces an ``(xyz, rgb)`` pair (``[P, 3]`` float32 each)
that is then expanded into the full Gaussian parameter set
(:class:`GaussianInitParams`) by :func:`init_from_points`.

Strategies:

  * :func:`vggt_unproject_points` — unproject every (kept) depth pixel
    from a :class:`MultiViewPrediction` into world coordinates and use
    the corresponding RGB pixel as its color. Matches what
    :mod:`tooth3d.fusion.unproject` produces, but returned as numpy
    arrays instead of an Open3D point cloud so we don't drag Open3D
    into the splatting venv.
  * :func:`random_in_bbox_points` — uniform points in a bounding box,
    grey color.
  * :func:`sphere_points` — uniform points on a spherical shell, grey
    color.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ``1 / (2 * sqrt(pi))`` — the 3DGS reference SH0 basis. The convention is:
#     rgb = 0.5 + sum_k(coeffs_k * sh_k(dir));   sh_0 = SH_C0
# so to store an RGB color in [0, 1] as an SH-DC value we use:
#     f_dc = (rgb - 0.5) / SH_C0
SH_C0 = 0.28209479177387814


@dataclass
class GaussianInitParams:
    """Fully-formed initial Gaussian parameters in *world* coordinates.

    All arrays are ``[P, ...]`` float32 / float numpy.

    Storage conventions match the 3DGS reference (and the .ply layout):
        * ``log_scales = log(physical_scale)``
        * ``quats``     normalized (w, x, y, z) rotations
        * ``opacities`` *logits* (inverse of sigmoid)
        * ``sh_dc``     DC (constant) SH coefficient per channel
        * ``sh_rest``   higher-order SH coefficients, ``[P, K-1, 3]``
                        where ``K = (sh_degree + 1) ** 2``. Empty if
                        ``sh_degree == 0``.
    """

    means: np.ndarray            # [P, 3]
    quats: np.ndarray            # [P, 4]
    log_scales: np.ndarray       # [P, 3]
    opacities: np.ndarray        # [P]
    sh_dc: np.ndarray            # [P, 3]
    sh_rest: np.ndarray          # [P, K-1, 3]
    sh_degree: int

    @property
    def num_points(self) -> int:
        return int(self.means.shape[0])


# ---------------------------------------------------------------------------
# Point-cloud strategies
# ---------------------------------------------------------------------------


def random_in_bbox_points(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    num_points: int = 50_000,
    seed: int = 0,
    color: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform points in a 3D bbox; constant grey colors."""
    rng = np.random.default_rng(seed)
    bbox_min = np.asarray(bbox_min, dtype=np.float32).reshape(3)
    bbox_max = np.asarray(bbox_max, dtype=np.float32).reshape(3)
    xyz = rng.uniform(low=bbox_min, high=bbox_max, size=(num_points, 3)).astype(np.float32)
    rgb = np.broadcast_to(np.asarray(color, dtype=np.float32), (num_points, 3)).copy()
    return xyz, rgb


def sphere_points(
    center: np.ndarray,
    radius: float,
    num_points: int = 50_000,
    seed: int = 0,
    color: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform points on a spherical shell of radius ``radius``."""
    rng = np.random.default_rng(seed)
    center = np.asarray(center, dtype=np.float32).reshape(3)
    dirs = rng.normal(size=(num_points, 3)).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
    xyz = center[None, :] + dirs * float(radius)
    rgb = np.broadcast_to(np.asarray(color, dtype=np.float32), (num_points, 3)).copy()
    return xyz, rgb


def vggt_unproject_points(
    prediction,  # tooth3d.models.base.MultiViewPrediction
    rgbs: list[np.ndarray],
    conf_quantile: float = 0.5,
    min_depth: float = 0.0,
    max_depth: float = 0.0,
    voxel_downsample_size: float = 0.0,
    max_points: int = 200_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-pixel unprojection of a :class:`MultiViewPrediction`.

    Mirrors :func:`tooth3d.fusion.unproject.unproject_multiview` but
    returns ``(xyz_world, rgb_in_01)`` numpy arrays directly (no Open3D
    dependency) and optionally voxel-downsamples + caps the total
    point count.
    """
    depths = np.asarray(prediction.depth, dtype=np.float32)
    if depths.ndim != 3:
        raise ValueError(f"prediction.depth must be [N, H, W]; got {depths.shape}")
    n, h, w = depths.shape

    if prediction.extrinsics is None:
        raise ValueError("VGGT prediction missing extrinsics; can't unproject.")
    extrinsics = np.asarray(prediction.extrinsics, dtype=np.float32)

    intrinsics = (
        np.asarray(prediction.intrinsics, dtype=np.float32)
        if prediction.intrinsics is not None
        else None
    )
    confs = (
        np.asarray(prediction.conf, dtype=np.float32)
        if getattr(prediction, "conf", None) is not None
        else None
    )

    finite_all = depths[np.isfinite(depths)]
    if finite_all.size == 0:
        raise ValueError("All predicted depths are non-finite.")
    if max_depth > 0:
        effective_max = float(max_depth)
    else:
        effective_max = float(np.quantile(finite_all, 0.98)) * 1.05
    effective_min = float(min_depth)

    all_xyz: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    for i in range(n):
        d = depths[i]
        rgb = np.asarray(rgbs[i])
        if rgb.shape[:2] != (h, w):
            # Fall back to nearest if there's a resolution mismatch; the
            # caller should normally pass `prediction.processed_images`.
            import cv2

            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

        if intrinsics is not None:
            fx = float(intrinsics[i, 0, 0])
            fy = float(intrinsics[i, 1, 1])
            cx = float(intrinsics[i, 0, 2])
            cy = float(intrinsics[i, 1, 2])
        else:
            fov_rad = np.deg2rad(70.0)
            fx = fy = 0.5 * w / np.tan(fov_rad / 2.0)
            cx, cy = w / 2.0, h / 2.0

        mask = np.isfinite(d) & (d > effective_min) & (d < effective_max)
        if confs is not None and conf_quantile > 0 and i < confs.shape[0]:
            c = confs[i]
            if c.shape == d.shape:
                finite_c = c[np.isfinite(c)]
                if finite_c.size > 0:
                    thr = float(np.quantile(finite_c, conf_quantile))
                    mask = mask & (c >= thr)
        if not np.any(mask):
            continue

        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        u = uu[mask].astype(np.float32)
        v = vv[mask].astype(np.float32)
        z = d[mask].astype(np.float32)

        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy
        p_cam = np.stack([x_cam, y_cam, z], axis=-1)

        R = extrinsics[i, :3, :3].astype(np.float32)
        t = extrinsics[i, :3, 3].astype(np.float32)
        # P_world = R^T @ (P_cam - t)  (because extrinsics are world->cam).
        p_world = (p_cam - t[None, :]) @ R

        all_xyz.append(p_world)
        all_rgb.append(rgb[mask].astype(np.float32) / 255.0)

    if not all_xyz:
        raise RuntimeError(
            "All views filtered out during VGGT unproject. "
            "Lower conf_quantile or relax depth bounds."
        )

    xyz = np.concatenate(all_xyz, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)

    if voxel_downsample_size > 0.0:
        xyz, rgb = _voxel_downsample(xyz, rgb, float(voxel_downsample_size))
    elif xyz.shape[0] > max_points * 1.5:
        # Auto: pick a voxel size that gets us into the right ballpark.
        bbox = xyz.max(axis=0) - xyz.min(axis=0)
        extent = float(np.linalg.norm(bbox))
        auto_vox = max(extent / 500.0, 1e-6)
        xyz, rgb = _voxel_downsample(xyz, rgb, auto_vox)

    if xyz.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        keep = rng.choice(xyz.shape[0], size=max_points, replace=False)
        xyz = xyz[keep]
        rgb = rgb[keep]

    return xyz.astype(np.float32), rgb.astype(np.float32)


def _voxel_downsample(
    xyz: np.ndarray, rgb: np.ndarray, voxel_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """Hash-based voxel downsample (no Open3D dependency).

    Picks one representative point per occupied voxel by averaging the
    points / colors that fall into it.
    """
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    # Pack 3 int32-range coords into one int64 hash for unique-by-row.
    # Range assumption: |coord| < 2**20 (good up to ~1 km at vox=1 mm).
    OFFSET = 1 << 20
    packed = (
        ((keys[:, 0] + OFFSET) & 0x1FFFFF) * (1 << 42)
        + ((keys[:, 1] + OFFSET) & 0x1FFFFF) * (1 << 21)
        + ((keys[:, 2] + OFFSET) & 0x1FFFFF)
    )
    order = np.argsort(packed)
    packed_sorted = packed[order]
    xyz_sorted = xyz[order]
    rgb_sorted = rgb[order]

    bounds = np.concatenate(
        ([0], np.where(np.diff(packed_sorted) != 0)[0] + 1, [packed_sorted.shape[0]])
    )
    n_voxels = bounds.shape[0] - 1
    out_xyz = np.zeros((n_voxels, 3), dtype=np.float32)
    out_rgb = np.zeros((n_voxels, 3), dtype=np.float32)
    for i in range(n_voxels):
        lo, hi = bounds[i], bounds[i + 1]
        out_xyz[i] = xyz_sorted[lo:hi].mean(axis=0)
        out_rgb[i] = rgb_sorted[lo:hi].mean(axis=0)
    return out_xyz, out_rgb


# ---------------------------------------------------------------------------
# Full Gaussian parameter construction
# ---------------------------------------------------------------------------


def _nn_mean_distance(xyz: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean distance to the k nearest neighbors, ``[P]``.

    Used to size each Gaussian's initial scale. Falls back to a constant
    if the point cloud is too small for a meaningful neighbor query.
    """
    n = xyz.shape[0]
    if n < k + 1:
        # Tiny clouds: just use 1% of the bbox diagonal as the scale.
        bbox = xyz.max(axis=0) - xyz.min(axis=0)
        diag = float(np.linalg.norm(bbox))
        return np.full((n,), max(diag * 0.01, 1e-3), dtype=np.float32)

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(xyz)
        d, _ = tree.query(xyz, k=k + 1)
        return d[:, 1:].mean(axis=1).astype(np.float32)
    except ImportError:
        # Heuristic fallback when scipy isn't available: use a global
        # constant tied to the bbox diagonal.
        bbox = xyz.max(axis=0) - xyz.min(axis=0)
        diag = float(np.linalg.norm(bbox))
        return np.full((n,), max(diag / max(1, n) ** (1.0 / 3.0), 1e-3), dtype=np.float32)


def _inverse_sigmoid(x: float) -> float:
    """``logit(x)``; safe for the standard 0.1 init."""
    x = float(np.clip(x, 1e-6, 1.0 - 1e-6))
    return float(np.log(x / (1.0 - x)))


def init_from_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    sh_degree: int = 0,
    init_scale_k: float = 1.0,
    init_opacity: float = 0.1,
) -> GaussianInitParams:
    """Build :class:`GaussianInitParams` from an ``(xyz, rgb)`` cloud.

    The chosen storage matches the 3DGS PLY layout in
    :mod:`tooth3d.splatting.ply_io`, so the resulting parameter tensors
    can be saved directly with no extra transforms.
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must be [P, 3]; got {xyz.shape}")
    if rgb.shape != xyz.shape:
        raise ValueError(f"rgb shape {rgb.shape} doesn't match xyz {xyz.shape}")

    nn_dist = _nn_mean_distance(xyz, k=3)
    physical_scale = np.clip(nn_dist * float(init_scale_k), 1e-6, None)
    log_scales = np.log(physical_scale)[:, None].repeat(3, axis=1).astype(np.float32)

    quats = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    quats[:, 0] = 1.0  # identity rotation, (w, x, y, z) layout.

    opacities = np.full(
        (xyz.shape[0],), _inverse_sigmoid(float(init_opacity)), dtype=np.float32
    )

    sh_dc = ((np.clip(rgb, 0.0, 1.0) - 0.5) / SH_C0).astype(np.float32)
    k_rest = max(0, (int(sh_degree) + 1) ** 2 - 1)
    sh_rest = np.zeros((xyz.shape[0], k_rest, 3), dtype=np.float32)

    return GaussianInitParams(
        means=xyz,
        quats=quats,
        log_scales=log_scales,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        sh_degree=int(sh_degree),
    )
