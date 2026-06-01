"""
Multi-view depth *unprojection* (HuggingFace-demo-style).

For models like VGGT-Omega whose per-view depth and camera poses are
self-consistent, but not millimeter-accurate, TSDF fusion produces
disconnected fragments under sub-voxel pose error. The official demos
side-step the problem entirely: they just unproject every depth pixel
into world coordinates using its own intrinsics and extrinsics, and
concatenate. The result is a colored point cloud that, while less crisp
than a clean TSDF surface, faithfully reflects what the model predicts.

This module implements exactly that path so we can match the demo's
behavior. Optionally, the concatenated point cloud is voxel-downsampled
and turned into a triangle mesh (Poisson / ball-pivoting).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from tqdm import tqdm


@dataclass
class UnprojectFusionSettings:
    """Settings for unprojection-based multi-view point cloud fusion.

    Conventions:
      * ``extrinsics`` are *world-to-camera* matrices (camera-from-world)
        in OpenCV coordinates, matching VGGT-Omega and DA3 output.
      * ``depths_m`` and the translation columns of extrinsics must be in
        the *same* units — we do NOT rescale either. (Use this fusion mode
        for models that already output a self-consistent scene scale.)
    """

    # Per-pixel pre-filter (in the model's own units; for VGGT-Omega this
    # is metric meters, for DA3 it's near-metric after invert_depth).
    # min_depth == 0 disables the lower bound; max_depth == 0 enables auto
    # (98th percentile of finite depths across all views).
    min_depth: float = 0.0
    max_depth: float = 0.0

    # Confidence quantile filter. If the model provides depth_conf, drop
    # pixels below the per-frame qth quantile of the confidence map.
    # 0.0 disables, 0.5 keeps top half, 0.7 keeps top 30 %, etc.
    conf_quantile: float = 0.5

    # 0 = auto (~scene_extent / 1000), positive = absolute voxel size in
    # scene units. Aggressive downsampling helps Poisson reconstruction.
    voxel_downsample_size: float = 0.0

    # Statistical outlier removal AFTER voxel downsampling. 0 disables.
    sor_neighbors: int = 20
    sor_std_ratio: float = 2.0

    # Meshing strategy:
    #   - "poisson" (best for smooth surfaces, default)
    #   - "ball_pivoting" (preserves more detail, sparser)
    #   - "none" (write an empty mesh placeholder; useful when point cloud
    #     is the deliverable)
    mesh_method: str = "poisson"
    poisson_depth: int = 9


def _intrinsic_matrix(
    K: np.ndarray | None, width: int, height: int, fov_deg: float
) -> tuple[float, float, float, float]:
    if K is not None:
        return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    fx = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)
    return fx, fx, width / 2.0, height / 2.0


def unproject_multiview(
    rgbs: list[np.ndarray],
    depths_m: np.ndarray,
    intrinsics: np.ndarray | None,
    extrinsics: np.ndarray | None,
    conf: np.ndarray | None,
    output_dir: str | Path,
    settings: UnprojectFusionSettings,
    fov_deg: float = 70.0,
) -> tuple[Path, Path]:
    """Unproject each view's depth into world coordinates and concatenate.

    Returns ``(mesh_path, point_cloud_path)`` of the reconstructed scene.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if extrinsics is None:
        raise ValueError(
            "unproject_multiview requires per-view camera poses (extrinsics)."
        )

    n = int(depths_m.shape[0])
    if n == 0:
        raise ValueError("No frames to unproject.")

    finite_all = depths_m[np.isfinite(depths_m)]
    if finite_all.size == 0:
        raise ValueError("Model returned no finite depths.")

    if settings.max_depth > 0:
        effective_max = float(settings.max_depth)
    else:
        effective_max = float(np.quantile(finite_all, 0.98)) * 1.05

    effective_min = float(settings.min_depth)

    all_points: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    kept_per_frame: list[int] = []

    for i in tqdm(range(n), desc="Unprojecting views"):
        rgb = np.asarray(rgbs[i])
        d = depths_m[i].astype(np.float32)
        h, w = d.shape

        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

        K_i = intrinsics[i] if intrinsics is not None else None
        fx, fy, cx, cy = _intrinsic_matrix(K_i, w, h, fov_deg)

        mask = np.isfinite(d) & (d > effective_min) & (d < effective_max)

        if conf is not None and settings.conf_quantile > 0 and i < conf.shape[0]:
            c = conf[i]
            if c.shape == d.shape:
                finite_c = c[np.isfinite(c)]
                if finite_c.size > 0:
                    threshold = float(np.quantile(finite_c, settings.conf_quantile))
                    mask = mask & (c >= threshold)

        if not np.any(mask):
            kept_per_frame.append(0)
            continue

        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        u = uu[mask].astype(np.float32)
        v = vv[mask].astype(np.float32)
        z = d[mask].astype(np.float32)

        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy
        P_cam = np.stack([x_cam, y_cam, z], axis=-1)  # [M, 3]

        # P_cam_col = R @ P_world_col + t  (camera-from-world).
        # => P_world_row = (P_cam_row - t_row) @ R  (row-vector form of R^T).
        E = extrinsics[i]
        R = E[:3, :3].astype(np.float32)
        t = E[:3, 3].astype(np.float32)
        P_world = (P_cam - t[None, :]) @ R

        colors = rgb[mask].astype(np.float32) / 255.0

        all_points.append(P_world)
        all_colors.append(colors)
        kept_per_frame.append(int(P_world.shape[0]))

    if not all_points:
        raise RuntimeError(
            "All views were filtered out. Try lowering min_depth, raising "
            "max_depth, or lowering conf_quantile."
        )

    pts = np.concatenate(all_points, axis=0)
    cols = np.concatenate(all_colors, axis=0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64))

    bbox = pcd.get_axis_aligned_bounding_box()
    extent = float(np.linalg.norm(bbox.get_extent()))
    if settings.voxel_downsample_size > 0:
        vox = float(settings.voxel_downsample_size)
    else:
        vox = max(extent / 1000.0, 1e-6)
    pcd = pcd.voxel_down_sample(vox)

    if settings.sor_neighbors > 0:
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=int(settings.sor_neighbors),
            std_ratio=float(settings.sor_std_ratio),
        )

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 4.0, max_nn=30)
    )
    # NOTE: do NOT call orient_normals_consistent_tangent_plane here — on
    # large point clouds (>~100k pts) it is known to hang for tens of
    # minutes inside Open3D's Riemannian graph traversal. Instead, orient
    # all normals to point toward the mean camera origin, which is the
    # correct outward direction for an inward-facing capture (intraoral,
    # bowl-shaped scenes, etc.). O(N) and effectively instant.
    if extrinsics is not None and extrinsics.shape[0] > 0:
        cam_origins = np.stack(
            [
                -extrinsics[i, :3, :3].T @ extrinsics[i, :3, 3]
                for i in range(extrinsics.shape[0])
            ],
            axis=0,
        )
        ref = cam_origins.mean(axis=0).astype(np.float64)
    else:
        ref = np.asarray(pcd.get_center(), dtype=np.float64)
    pcd.orient_normals_towards_camera_location(camera_location=ref)

    pcd_path = output_dir / "teeth_points.ply"
    o3d.io.write_point_cloud(str(pcd_path), pcd)

    mesh = _build_mesh(pcd, settings, vox)

    mesh_path = output_dir / "teeth_mesh.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)

    return mesh_path, pcd_path


def _build_mesh(
    pcd: o3d.geometry.PointCloud,
    settings: UnprojectFusionSettings,
    voxel_size: float,
) -> o3d.geometry.TriangleMesh:
    method = settings.mesh_method.lower()
    if method == "none":
        return o3d.geometry.TriangleMesh()

    mesh: o3d.geometry.TriangleMesh | None = None
    if method == "poisson":
        try:
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=int(settings.poisson_depth)
            )
            densities = np.asarray(densities)
            if densities.size > 0:
                keep = densities > np.quantile(densities, 0.05)
                mesh.remove_vertices_by_mask(~keep)
            mesh.compute_vertex_normals()
            if len(mesh.triangles) == 0:
                mesh = None
        except Exception:
            mesh = None
    elif method == "ball_pivoting":
        try:
            radii = [voxel_size, voxel_size * 2.0, voxel_size * 4.0, voxel_size * 8.0]
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pcd, o3d.utility.DoubleVector(radii)
            )
            mesh.compute_vertex_normals()
            if len(mesh.triangles) == 0:
                mesh = None
        except Exception:
            mesh = None
    else:
        raise ValueError(
            f"Unknown mesh_method '{settings.mesh_method}'. "
            "Use 'poisson', 'ball_pivoting', or 'none'."
        )

    return mesh if mesh is not None else o3d.geometry.TriangleMesh()
