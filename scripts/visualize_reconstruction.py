from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import open3d as o3d
import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _parse_bg(value: str) -> np.ndarray:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 3:
        raise typer.BadParameter("Background must be 'r,g,b' in [0,1], e.g. 0,0,0")
    try:
        rgb = np.array([float(v) for v in parts], dtype=np.float64)
    except ValueError as exc:
        raise typer.BadParameter("Background values must be floats") from exc
    if np.any(rgb < 0.0) or np.any(rgb > 1.0):
        raise typer.BadParameter("Background values must be in [0,1]")
    return rgb


def _load_mesh(path: Path) -> o3d.geometry.TriangleMesh:
    if not path.exists():
        raise typer.BadParameter(f"Mesh file not found: {path}")
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty():
        raise typer.BadParameter(f"Mesh is empty: {path}")
    mesh.compute_vertex_normals()
    return mesh


def _load_points(path: Path) -> o3d.geometry.PointCloud:
    if not path.exists():
        raise typer.BadParameter(f"Point cloud file not found: {path}")
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise typer.BadParameter(f"Point cloud is empty: {path}")
    if not pcd.has_normals():
        pcd.estimate_normals()
    return pcd


def _poisson_mesh(
    pcd: o3d.geometry.PointCloud,
    depth: int,
    density_quantile: float,
    sor_neighbors: int,
    sor_std_ratio: float,
    normal_k: int,
    voxel_size: float,
) -> o3d.geometry.TriangleMesh:
    """Reconstruct a clean surface from a point cloud via screened Poisson.

    Steps: optional statistical outlier removal → voxel downsample (uniform
    density) → oriented normal estimation → Poisson reconstruction → trim the
    lowest-density vertices (the inflated "balloon" regions Poisson invents
    where the cloud is sparse).
    """
    if sor_neighbors > 0:
        n0 = len(pcd.points)
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=sor_neighbors, std_ratio=sor_std_ratio
        )
        typer.echo(f"Outlier removal: {n0:,} → {len(pcd.points):,} points")

    # Voxel downsample → uniform density. This is the main cure for the noisy
    # "Failed to close loop" iso-surface warnings and lumpy Poisson output.
    # voxel_size < 0 → auto (bbox diagonal / 512); 0 → skip.
    if voxel_size != 0:
        if voxel_size < 0:
            diag = np.linalg.norm(
                pcd.get_max_bound() - pcd.get_min_bound()
            )
            voxel_size = float(diag) / 512.0
        n0 = len(pcd.points)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        typer.echo(
            f"Voxel downsample (size={voxel_size:.5f}): "
            f"{n0:,} → {len(pcd.points):,} points"
        )

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=normal_k)
    )
    pcd.orient_normals_consistent_tangent_plane(k=normal_k)

    typer.echo(f"Running Poisson reconstruction (depth={depth}) …")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth
    )

    if density_quantile > 0:
        densities = np.asarray(densities)
        cutoff = np.quantile(densities, density_quantile)
        keep = densities >= cutoff
        n_before = len(mesh.vertices)
        mesh.remove_vertices_by_mask(~keep)
        typer.echo(
            f"Density trim (q={density_quantile}): removed "
            f"{n_before - len(mesh.vertices):,} low-density verts"
        )

    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    mesh.compute_vertex_normals()
    return mesh


def _run_viewer(
    geometries: list[o3d.geometry.Geometry],
    title: str,
    point_size: float,
    bg_rgb: np.ndarray,
    screenshots_dir: Path,
) -> None:
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=title, width=1400, height=900)
    for geom in geometries:
        vis.add_geometry(geom)

    render = vis.get_render_option()
    render.point_size = point_size
    render.background_color = bg_rgb
    render.mesh_show_back_face = True

    def _save_screenshot(v: o3d.visualization.Visualizer) -> bool:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = screenshots_dir / f"reconstruction_{ts}.png"
        v.capture_screen_image(str(out), do_render=True)
        typer.echo(f"Saved screenshot: {out}")
        return False

    vis.register_key_callback(ord("S"), _save_screenshot)

    typer.echo("Interactive viewer controls:")
    typer.echo("- Left drag: rotate")
    typer.echo("- Shift + left drag: translate")
    typer.echo("- Mouse wheel: zoom")
    typer.echo("- Press S: save screenshot")

    vis.run()
    vis.destroy_window()


def _show(
    mode: Annotated[
        str,
        typer.Option(help="What to visualize: mesh, points, or both."),
    ] = "both",
    mesh: Annotated[
        Path,
        typer.Option(help="Path to reconstructed mesh (.ply)."),
    ] = Path("outputs/depth_anything_v3_run/reconstruction/teeth_mesh.ply"),
    points: Annotated[
        Path,
        typer.Option(help="Path to reconstructed point cloud (.ply)."),
    ] = Path("outputs/depth_anything_v3_run/reconstruction/teeth_points.ply"),
    point_size: Annotated[
        float,
        typer.Option(help="Point size in viewer (used for point cloud)."),
    ] = 2.0,
    bg: Annotated[
        str,
        typer.Option(help="Background color as r,g,b with values in [0,1]."),
    ] = "0,0,0",
    screenshots_dir: Annotated[
        Path,
        typer.Option(help="Where screenshot files are saved when you press S."),
    ] = Path("outputs/screenshots"),
) -> None:
    requested = mode.lower().strip()
    if requested not in {"mesh", "points", "both"}:
        raise typer.BadParameter("mode must be one of: mesh, points, both")

    geometries: list[o3d.geometry.Geometry] = []
    if requested in {"mesh", "both"}:
        geometries.append(_load_mesh(mesh))
    if requested in {"points", "both"}:
        geometries.append(_load_points(points))

    if not geometries:
        raise typer.BadParameter("No geometries loaded. Check paths and mode.")

    bg_rgb = _parse_bg(bg)
    _run_viewer(
        geometries=geometries,
        title="Tooth3D Reconstruction Viewer",
        point_size=point_size,
        bg_rgb=bg_rgb,
        screenshots_dir=screenshots_dir,
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    mode: Annotated[
        str,
        typer.Option(help="What to visualize: mesh, points, or both."),
    ] = "both",
    mesh: Annotated[
        Path,
        typer.Option(help="Path to reconstructed mesh (.ply)."),
    ] = Path("outputs/depth_anything_v3_run/reconstruction/teeth_mesh.ply"),
    points: Annotated[
        Path,
        typer.Option(help="Path to reconstructed point cloud (.ply)."),
    ] = Path("outputs/depth_anything_v3_run/reconstruction/teeth_points.ply"),
    point_size: Annotated[
        float,
        typer.Option(help="Point size in viewer (used for point cloud)."),
    ] = 2.0,
    bg: Annotated[
        str,
        typer.Option(help="Background color as r,g,b with values in [0,1]."),
    ] = "0,0,0",
    screenshots_dir: Annotated[
        Path,
        typer.Option(help="Where screenshot files are saved when you press S."),
    ] = Path("outputs/screenshots"),
) -> None:
    if ctx.invoked_subcommand is None:
        _show(mode, mesh, points, point_size, bg, screenshots_dir)


@app.command("show")
def show_command(
    mode: Annotated[
        str,
        typer.Option(help="What to visualize: mesh, points, or both."),
    ] = "both",
    mesh: Annotated[
        Path,
        typer.Option(help="Path to reconstructed mesh (.ply)."),
    ] = Path("outputs/depth_anything_v3_run/reconstruction/teeth_mesh.ply"),
    points: Annotated[
        Path,
        typer.Option(help="Path to reconstructed point cloud (.ply)."),
    ] = Path("outputs/depth_anything_v3_run/reconstruction/teeth_points.ply"),
    point_size: Annotated[
        float,
        typer.Option(help="Point size in viewer (used for point cloud)."),
    ] = 2.0,
    bg: Annotated[
        str,
        typer.Option(help="Background color as r,g,b with values in [0,1]."),
    ] = "0,0,0",
    screenshots_dir: Annotated[
        Path,
        typer.Option(help="Where screenshot files are saved when you press S."),
    ] = Path("outputs/screenshots"),
) -> None:
    _show(mode, mesh, points, point_size, bg, screenshots_dir)


@app.command("mesh")
def mesh_command(
    points: Annotated[
        Path,
        typer.Option(help="Input point cloud (.ply) to reconstruct a surface from."),
    ] = Path("outputs/mast3r_mouth/teeth_points.ply"),
    out: Annotated[
        Path,
        typer.Option(help="Where to write the reconstructed surface mesh (.ply)."),
    ] = Path("outputs/mast3r_mouth/teeth_mesh_poisson.ply"),
    depth: Annotated[
        int,
        typer.Option(help="Poisson octree depth. Higher = more detail + more noise (8-10)."),
    ] = 9,
    density_quantile: Annotated[
        float,
        typer.Option(help="Trim this lowest fraction of vertices by density (0-0.2). Removes balloon artifacts."),
    ] = 0.05,
    sor_neighbors: Annotated[
        int,
        typer.Option(help="Statistical outlier removal neighbours (0 = skip)."),
    ] = 20,
    sor_std_ratio: Annotated[
        float,
        typer.Option(help="Statistical outlier removal std ratio (lower = more aggressive)."),
    ] = 2.0,
    normal_k: Annotated[
        int,
        typer.Option(help="Neighbours used for normal estimation/orientation."),
    ] = 30,
    voxel_size: Annotated[
        float,
        typer.Option(help="Voxel downsample size for uniform density. <0 = auto, 0 = off."),
    ] = -1.0,
    show: Annotated[
        bool,
        typer.Option(help="Open the viewer on the result after saving."),
    ] = True,
) -> None:
    """Rebuild a clean surface from a (cleaned) point cloud via Poisson reconstruction."""
    pcd = _load_points(points)
    mesh = _poisson_mesh(
        pcd, depth, density_quantile, sor_neighbors, sor_std_ratio, normal_k,
        voxel_size,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out), mesh)
    typer.echo(
        f"Saved mesh ({len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris) → {out}"
    )
    if show:
        _run_viewer(
            geometries=[mesh],
            title="Tooth3D Poisson Surface",
            point_size=2.0,
            bg_rgb=_parse_bg("0,0,0"),
            screenshots_dir=Path("outputs/screenshots"),
        )


if __name__ == "__main__":
    app()

