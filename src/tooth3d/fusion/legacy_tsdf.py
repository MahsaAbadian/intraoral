from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from tqdm import tqdm


@dataclass
class TSDFSettings:
    fov_deg: float = 70.0
    min_depth_m: float = 0.03
    max_depth_m: float = 0.25
    invert_depth: bool = True
    voxel_length: float = 0.0015
    sdf_trunc: float = 0.004
    depth_trunc_m: float = 0.30


def _intrinsics_from_fov(width: int, height: int, fov_deg: float) -> o3d.camera.PinholeCameraIntrinsic:
    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)
    return o3d.camera.PinholeCameraIntrinsic(width, height, f, f, width / 2.0, height / 2.0)


def _depth_to_metric(depth_norm: np.ndarray, min_depth_m: float, max_depth_m: float, invert: bool) -> np.ndarray:
    d = 1.0 - depth_norm if invert else depth_norm
    metric = min_depth_m + d * (max_depth_m - min_depth_m)
    return metric.astype(np.float32)


def reconstruct_tsdf(
    frame_paths: list[Path],
    depth_paths: list[Path],
    output_dir: str | Path,
    settings: TSDFSettings,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not frame_paths or not depth_paths:
        raise ValueError("No frames/depth maps found for reconstruction.")

    first_rgb = cv2.cvtColor(cv2.imread(str(frame_paths[0])), cv2.COLOR_BGR2RGB)
    h, w = first_rgb.shape[:2]
    intrinsic = _intrinsics_from_fov(w, h, settings.fov_deg)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=settings.voxel_length,
        sdf_trunc=settings.sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    odom_opt = o3d.pipelines.odometry.OdometryOption()
    jacobian = o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm()
    cam_to_world = np.eye(4, dtype=np.float64)
    prev_rgbd = None

    for frame_path, depth_path in tqdm(zip(frame_paths, depth_paths), total=len(depth_paths), desc="TSDF fusion"):
        bgr = cv2.imread(str(frame_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth_norm = np.load(depth_path)
        depth_m = _depth_to_metric(
            depth_norm,
            min_depth_m=settings.min_depth_m,
            max_depth_m=settings.max_depth_m,
            invert=settings.invert_depth,
        )

        depth_m = np.clip(depth_m, 0.0, settings.depth_trunc_m)
        color_o3d = o3d.geometry.Image(rgb)
        depth_o3d = o3d.geometry.Image(depth_m)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=1.0,
            depth_trunc=settings.depth_trunc_m,
            convert_rgb_to_intensity=False,
        )

        if prev_rgbd is not None:
            ok, transform, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
                prev_rgbd,
                rgbd,
                intrinsic,
                np.eye(4),
                jacobian,
                odom_opt,
            )
            if ok:
                cam_to_world = cam_to_world @ np.linalg.inv(transform)

        world_to_cam = np.linalg.inv(cam_to_world)
        volume.integrate(rgbd, intrinsic, world_to_cam)
        prev_rgbd = rgbd

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    pcd = volume.extract_point_cloud()

    mesh_path = output_dir / "teeth_mesh.ply"
    pcd_path = output_dir / "teeth_points.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    o3d.io.write_point_cloud(str(pcd_path), pcd)
    return mesh_path, pcd_path

