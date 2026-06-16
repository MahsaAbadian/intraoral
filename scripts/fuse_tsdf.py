"""
TSDF-fuse CUT3R per-view depth maps into a single clean surface.

Naively concatenating CUT3R's ~100 per-frame pointmaps stacks slightly
misaligned depth "shells" on top of each other, producing the quilted/waffle
texture seen in `teeth_points.ply`. TSDF fusion fixes this at the fusion
stage: every frame's depth map is integrated into a shared truncated signed
distance volume, so overlapping observations *average* into one surface
instead of layering. Marching cubes then extracts a smooth mesh.

Input is the per-view dump written by `run_cut3r.py` with
`save_per_view: true` (one npz per frame: world-frame pointmap, color,
confidence, cam2world, intrinsics). Runs fine on the Mac — pull
`outputs/cut3r_mouth/per_view/` from the cluster first.

Usage
-----
    source .venv/bin/activate   # needs open3d
    python scripts/fuse_tsdf.py \\
        --per-view outputs/cut3r_mouth/per_view \\
        --out-dir outputs/cut3r_mouth

Outputs
-------
    <out-dir>/tsdf_mesh.ply     fused triangle mesh (marching cubes)
    <out-dir>/tsdf_points.ply   fused point cloud (one point per surface voxel)
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import open3d as o3d
import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _load_frame(npz_path: Path) -> dict:
    d = np.load(npz_path)
    return {
        "points": d["points"],        # [H,W,3] world-frame pointmap
        "color": d["color"],          # [H,W,3] float 0..1
        "conf": d["conf"],            # [H,W]
        "cam2world": d["cam2world"],  # [4,4]
        "intrinsics": d["intrinsics"],  # [3,3]
    }


def _depth_from_pointmap(points: np.ndarray, cam2world: np.ndarray) -> np.ndarray:
    """Per-pixel z-depth: transform the world-frame pointmap into the camera frame."""
    h, w, _ = points.shape
    w2c = np.linalg.inv(cam2world)
    pts_cam = points.reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]
    return pts_cam[:, 2].reshape(h, w).astype(np.float32)


def _estimate_scene_stats(
    files: list[Path], min_conf_thr: float
) -> tuple[float, float]:
    """Robust scene diagonal + p99 depth from a subsample of frames (for auto knobs)."""
    sample = files[:: max(1, len(files) // 16)]
    pts_parts, depth_parts = [], []
    for f in sample:
        fr = _load_frame(f)
        depth = _depth_from_pointmap(fr["points"], fr["cam2world"])
        mask = (
            (fr["conf"] > min_conf_thr)
            & np.isfinite(fr["points"]).all(axis=-1)
            & np.isfinite(depth)
            & (depth > 0)
        )
        if mask.any():
            pts_parts.append(fr["points"][mask])
            depth_parts.append(depth[mask])
    if not pts_parts:
        raise typer.BadParameter(
            f"No valid points above min_conf_thr={min_conf_thr} — lower the threshold."
        )
    pts = np.concatenate(pts_parts)
    depths = np.concatenate(depth_parts)
    lo, hi = np.percentile(pts, [1, 99], axis=0)
    diag = float(np.linalg.norm(hi - lo))
    depth_p99 = float(np.percentile(depths, 99))
    return diag, depth_p99


@app.command()
def fuse(
    per_view: Annotated[Path, typer.Option("--per-view", help="Folder of per-frame npz dumps from run_cut3r.py (save_per_view: true).")] = Path("outputs/cut3r_mouth/per_view"),
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Where to write tsdf_mesh.ply / tsdf_points.ply.")] = Path("outputs/cut3r_mouth"),
    min_conf_thr: Annotated[float, typer.Option("--min-conf-thr", help="Drop pixels below this CUT3R confidence (conf >= 1.0).")] = 1.5,
    voxel_size: Annotated[float, typer.Option("--voxel-size", help="TSDF voxel edge in scene units. 0 = auto (scene diagonal / 256).")] = 0.0,
    sdf_trunc_factor: Annotated[float, typer.Option("--sdf-trunc-factor", help="SDF truncation distance as a multiple of voxel size.")] = 4.0,
    depth_trunc: Annotated[float, typer.Option("--depth-trunc", help="Ignore depth beyond this (scene units). 0 = auto (1.5 x p99 depth).")] = 0.0,
    every: Annotated[int, typer.Option("--every", help="Integrate every Nth frame (1 = all).")] = 1,
) -> None:
    """Integrate per-view depth maps into a TSDF volume and extract mesh + points."""
    files = sorted(per_view.glob("*.npz"))
    if not files:
        raise typer.BadParameter(
            f"No npz files in {per_view}. Re-run run_cut3r.py with save_per_view: true."
        )
    files = files[::every]
    typer.echo(f"Frames: {len(files)} (every={every}) from {per_view}")

    diag, depth_p99 = _estimate_scene_stats(files, min_conf_thr)
    _voxel = voxel_size if voxel_size > 0 else diag / 256.0
    _depth_trunc = depth_trunc if depth_trunc > 0 else 1.5 * depth_p99
    _sdf_trunc = sdf_trunc_factor * _voxel
    typer.echo(
        f"Scene diag ~{diag:.4f}, p99 depth ~{depth_p99:.4f} → "
        f"voxel={_voxel:.5f}, sdf_trunc={_sdf_trunc:.5f}, depth_trunc={_depth_trunc:.4f}"
    )

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=_voxel,
        sdf_trunc=_sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for i, f in enumerate(files):
        fr = _load_frame(f)
        depth = _depth_from_pointmap(fr["points"], fr["cam2world"])
        mask = (
            (fr["conf"] > min_conf_thr)
            & np.isfinite(depth)
            & (depth > 0)
        )
        depth[~mask] = 0.0  # zero depth = invalid pixel for Open3D integration

        h, w = depth.shape
        color_u8 = np.ascontiguousarray(
            np.clip(fr["color"] * 255.0, 0, 255).astype(np.uint8)
        )
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color_u8),
            o3d.geometry.Image(np.ascontiguousarray(depth)),
            depth_scale=1.0,
            depth_trunc=_depth_trunc,
            convert_rgb_to_intensity=False,
        )
        K = fr["intrinsics"]
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            w, h, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        )
        extrinsic = np.linalg.inv(fr["cam2world"])  # Open3D wants world->camera
        volume.integrate(rgbd, intrinsic, extrinsic)
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            typer.echo(f"Integrated {i + 1}/{len(files)} frames")

    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    mesh_path = out_dir / "tsdf_mesh.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    typer.echo(f"Saved mesh: {len(mesh.vertices):,} vertices → {mesh_path}")

    pcd = volume.extract_point_cloud()
    points_path = out_dir / "tsdf_points.ply"
    o3d.io.write_point_cloud(str(points_path), pcd)
    typer.echo(f"Saved points: {len(pcd.points):,} → {points_path}")

    typer.echo(
        "View with: python scripts/visualize_reconstruction.py show --mode mesh "
        f"--mesh {mesh_path}"
    )


if __name__ == "__main__":
    app()
