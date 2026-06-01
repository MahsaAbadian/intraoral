from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from tqdm import tqdm


@dataclass
class TSDFFusionSettings:
    """TSDF fusion knobs (model-agnostic — used by DA3 and VGGT-Omega)."""

    voxel_length: float = 0.0008
    sdf_trunc: float = 0.003
    depth_trunc_m: float = 0.20
    min_conf: float = 0.0
    depth_scale: float = 1.0
    invert_depth: bool = False  # set True if the model output is disparity (1/depth) instead of depth
    # Fallback intrinsics if the model doesn't return any (used only if needed).
    fov_deg: float = 70.0


def _intrinsic_from_matrix(K: np.ndarray, width: int, height: int) -> o3d.camera.PinholeCameraIntrinsic:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    return o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)


def _intrinsic_from_fov(width: int, height: int, fov_deg: float) -> o3d.camera.PinholeCameraIntrinsic:
    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)
    return o3d.camera.PinholeCameraIntrinsic(width, height, f, f, width / 2.0, height / 2.0)


def _extrinsic_4x4(ext: np.ndarray | None) -> np.ndarray:
    if ext is None:
        return np.eye(4, dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :4] = ext.astype(np.float64)
    return mat


def fuse_tsdf(
    rgbs: list[np.ndarray],
    depths_m: np.ndarray,
    intrinsics: np.ndarray | None,
    extrinsics: np.ndarray | None,
    conf: np.ndarray | None,
    output_dir: str | Path,
    settings: TSDFFusionSettings,
) -> tuple[Path, Path]:
    """
    Fuse multi-view depth + camera poses into a single TSDF volume.

    Works with any multi-view depth model that returns the shared
    :class:`MultiViewPrediction` schema (DA3, VGGT-Omega, ...).

    Arguments:
        rgbs: list of N HxWx3 uint8 RGB images (use the model's processed_images).
        depths_m: [N, H, W] float32 metric depth in meters.
        intrinsics: [N, 3, 3] or None.
        extrinsics: [N, 3, 4] world-to-camera (OpenCV / COLMAP) or None.
        conf: [N, H, W] confidence map (optional, used for filtering).
        output_dir: directory to write the mesh/point cloud into.
        settings: TSDF settings.

    Returns:
        (mesh_path, point_cloud_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(rgbs) == 0 or depths_m.shape[0] == 0:
        raise ValueError("No frames/depth maps provided for DA3 reconstruction.")

    height, width = rgbs[0].shape[:2]

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=settings.voxel_length,
        sdf_trunc=settings.sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    fallback_intrinsic = _intrinsic_from_fov(width, height, settings.fov_deg)

    integrated_pixels = 0
    for i, rgb in enumerate(tqdm(rgbs, desc="DA3 TSDF fusion")):
        raw = depths_m[i].astype(np.float32)
        if settings.invert_depth:
            raw = 1.0 / np.clip(raw, 1e-6, None)
        depth = raw * float(settings.depth_scale)

        if conf is not None and settings.min_conf > 0.0:
            mask = conf[i] >= settings.min_conf
            depth = np.where(mask, depth, 0.0).astype(np.float32)

        depth = np.clip(depth, 0.0, settings.depth_trunc_m)
        integrated_pixels += int(np.count_nonzero(depth))

        intrinsic = (
            _intrinsic_from_matrix(intrinsics[i], width, height)
            if intrinsics is not None
            else fallback_intrinsic
        )

        extrinsic = _extrinsic_4x4(extrinsics[i] if extrinsics is not None else None)
        # The model returns poses in its own scene scale; the depth has been
        # rescaled by `depth_scale` to land in real intraoral meters, so the
        # translation column must be rescaled by the same factor to keep the
        # camera origin consistent with the rescaled depth. Without this each
        # view ends up at a wildly different position and TSDF fuses into
        # multiple disconnected fragments.
        extrinsic[:3, 3] *= float(settings.depth_scale)

        rgb_c = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth_c = np.ascontiguousarray(depth, dtype=np.float32)
        color_o3d = o3d.geometry.Image(rgb_c)
        depth_o3d = o3d.geometry.Image(depth_c)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=1.0,
            depth_trunc=settings.depth_trunc_m,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, extrinsic)

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    pcd = volume.extract_point_cloud()

    if integrated_pixels == 0 or len(mesh.vertices) == 0:
        raise RuntimeError(
            "TSDF produced an empty mesh. Likely cause: depth values do not fit your "
            "depth_trunc_m / voxel_length settings.\n"
            f"  depth_scale={settings.depth_scale}, depth_trunc_m={settings.depth_trunc_m}, "
            f"voxel_length={settings.voxel_length}\n"
            "Try one of:\n"
            "  --depth-scale <factor>     (e.g. 0.1 if DA3 returns ~1-3 and you want 0.1-0.3 m)\n"
            "  --depth-trunc-m <meters>   (raise it above your max depth value)\n"
            "  --voxel-length <meters>    (10x bigger if your scene scale is bigger)\n"
        )

    mesh_path = output_dir / "teeth_mesh.ply"
    pcd_path = output_dir / "teeth_points.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    o3d.io.write_point_cloud(str(pcd_path), pcd)
    return mesh_path, pcd_path
