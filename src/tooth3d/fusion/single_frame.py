from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d


MeshMethod = str  # "grid" | "poisson" | "ball_pivoting"


@dataclass
class SingleFrameSettings:
    fov_deg: float = 70.0
    depth_scale: float = 1.0
    min_depth_m: float = 0.0
    max_depth_m: float = 1.0
    downsample_factor: int = 1
    mesh_method: MeshMethod = "grid"
    poisson_depth: int = 8
    grid_edge_threshold_m: float = 0.01  # max allowed depth jump between neighbors in a triangle
    invert_depth: bool = False  # set True if checkpoint outputs disparity (1/depth)


def _intrinsics_from_fov(width: int, height: int, fov_deg: float) -> tuple[float, float, float, float]:
    fx = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def _intrinsics_from_matrix(K: np.ndarray) -> tuple[float, float, float, float]:
    return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])


def _depth_to_xyz(
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    h, w = depth_m.shape
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m
    x = (uu - cx) * z / fx
    y = (vv - cy) * z / fy
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _grid_mesh_from_depth(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    valid: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    edge_threshold_m: float,
) -> o3d.geometry.TriangleMesh:
    """
    Build a mesh directly from the depth-map grid structure.
    For each 2x2 block of pixels, emit up to 2 triangles if all 4 are valid
    and depth differences are small enough (skipping depth discontinuities).
    """
    h, w = depth_m.shape
    xyz = _depth_to_xyz(depth_m, fx, fy, cx, cy)

    flat_xyz = xyz.reshape(-1, 3)
    flat_color = (rgb.reshape(-1, 3).astype(np.float64) / 255.0)
    flat_valid = valid.reshape(-1)

    def idx(v: int, u: int) -> int:
        return v * w + u

    triangles: list[tuple[int, int, int]] = []

    v_range = np.arange(0, h - 1)
    u_range = np.arange(0, w - 1)
    vv, uu = np.meshgrid(v_range, u_range, indexing="ij")

    i00 = (vv * w + uu).reshape(-1)
    i10 = ((vv + 1) * w + uu).reshape(-1)
    i01 = (vv * w + (uu + 1)).reshape(-1)
    i11 = ((vv + 1) * w + (uu + 1)).reshape(-1)

    valid_all = flat_valid[i00] & flat_valid[i10] & flat_valid[i01] & flat_valid[i11]

    d00 = flat_xyz[i00, 2]
    d10 = flat_xyz[i10, 2]
    d01 = flat_xyz[i01, 2]
    d11 = flat_xyz[i11, 2]

    # Skip triangles spanning a big depth jump (an edge).
    def _small_jump(a, b, c) -> np.ndarray:
        return (
            (np.abs(a - b) < edge_threshold_m)
            & (np.abs(b - c) < edge_threshold_m)
            & (np.abs(a - c) < edge_threshold_m)
        )

    tri1_ok = valid_all & _small_jump(d00, d10, d11)
    tri2_ok = valid_all & _small_jump(d00, d11, d01)

    tri1 = np.stack([i00[tri1_ok], i10[tri1_ok], i11[tri1_ok]], axis=-1)
    tri2 = np.stack([i00[tri2_ok], i11[tri2_ok], i01[tri2_ok]], axis=-1)
    all_tris = np.concatenate([tri1, tri2], axis=0)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(flat_xyz.astype(np.float64))
    mesh.vertex_colors = o3d.utility.Vector3dVector(flat_color)
    if all_tris.size > 0:
        mesh.triangles = o3d.utility.Vector3iVector(all_tris.astype(np.int32))

    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def _poisson_mesh(pcd: o3d.geometry.PointCloud, depth: int) -> o3d.geometry.TriangleMesh | None:
    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
        densities = np.asarray(densities)
        if densities.size > 0:
            keep = densities > np.quantile(densities, 0.05)
            mesh.remove_vertices_by_mask(~keep)
        mesh.compute_vertex_normals()
        if len(mesh.triangles) == 0:
            return None
        return mesh
    except Exception:
        return None


def _ball_pivoting_mesh(pcd: o3d.geometry.PointCloud) -> o3d.geometry.TriangleMesh | None:
    try:
        radii = [0.001, 0.002, 0.004, 0.008, 0.016]
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd,
            o3d.utility.DoubleVector(radii),
        )
        mesh.compute_vertex_normals()
        if len(mesh.triangles) == 0:
            return None
        return mesh
    except Exception:
        return None


def reconstruct_single_frame(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsic_matrix: np.ndarray | None,
    output_dir: str | Path,
    settings: SingleFrameSettings,
) -> tuple[Path, Path]:
    """
    Build a 3D surface (point cloud + mesh) from a single RGB image + depth map.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    h, w = depth_m.shape
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    depth_raw = np.ascontiguousarray(depth_m, dtype=np.float32)
    if settings.invert_depth:
        depth_raw = 1.0 / np.clip(depth_raw, 1e-6, None)
    depth_m = depth_raw * float(settings.depth_scale)

    if intrinsic_matrix is not None:
        fx, fy, cx, cy = _intrinsics_from_matrix(intrinsic_matrix)
    else:
        fx, fy, cx, cy = _intrinsics_from_fov(w, h, settings.fov_deg)

    step = max(1, int(settings.downsample_factor))
    if step > 1:
        depth_m = depth_m[::step, ::step]
        rgb = rgb[::step, ::step]
        h, w = depth_m.shape
        fx /= step
        fy /= step
        cx /= step
        cy /= step

    valid = (
        np.isfinite(depth_m)
        & (depth_m > settings.min_depth_m)
        & (depth_m < settings.max_depth_m)
    )
    if not np.any(valid):
        raise ValueError(
            f"No valid depth samples after filtering "
            f"(min={settings.min_depth_m}, max={settings.max_depth_m}). "
            f"Try widening the range or adjusting depth_scale."
        )

    xyz = _depth_to_xyz(depth_m, fx, fy, cx, cy)
    pts = xyz[valid]
    cols = (rgb[valid].astype(np.float64) / 255.0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(cols)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
    )
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

    pcd_path = output_dir / "teeth_points.ply"
    o3d.io.write_point_cloud(str(pcd_path), pcd)

    method = settings.mesh_method.lower()
    mesh: o3d.geometry.TriangleMesh | None = None

    if method == "grid":
        mesh = _grid_mesh_from_depth(
            rgb=rgb,
            depth_m=depth_m,
            valid=valid,
            fx=fx, fy=fy, cx=cx, cy=cy,
            edge_threshold_m=settings.grid_edge_threshold_m,
        )
    elif method == "poisson":
        mesh = _poisson_mesh(pcd, depth=settings.poisson_depth)
        if mesh is None:
            mesh = _ball_pivoting_mesh(pcd)
        if mesh is None:
            mesh = _grid_mesh_from_depth(rgb, depth_m, valid, fx, fy, cx, cy, settings.grid_edge_threshold_m)
    elif method == "ball_pivoting":
        mesh = _ball_pivoting_mesh(pcd)
        if mesh is None:
            mesh = _grid_mesh_from_depth(rgb, depth_m, valid, fx, fy, cx, cy, settings.grid_edge_threshold_m)
    else:
        raise ValueError(f"Unknown mesh_method '{settings.mesh_method}'. Use 'grid', 'poisson', or 'ball_pivoting'.")

    mesh_path = output_dir / "teeth_mesh.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)

    return mesh_path, pcd_path
