"""
Single-frame 3D reconstruction CLI for Depth Anything 3 (DA3).

This is a thin Typer wrapper around
:func:`tooth3d.pipeline.single_frame_runner.run_single_frame_pipeline`, which
is model-agnostic and works with any registered multi-view depth model.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.pipeline.single_frame_runner import run_single_frame_pipeline

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = "configs/depth_anything_v3.yaml"


def _run(
    config_path: str,
    frame_index: int | None,
    depth_scale: float,
    min_depth_m: float | None,
    max_depth_m: float | None,
    downsample_factor: int,
    mesh_method: str,
    poisson_depth: int,
    grid_edge_threshold_m: float | None,
    invert_depth: bool,
) -> None:
    try:
        run_single_frame_pipeline(
            config_path,
            frame_index=frame_index,
            depth_scale=depth_scale,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            downsample_factor=downsample_factor,
            mesh_method=mesh_method,
            poisson_depth=poisson_depth,
            grid_edge_threshold_m=grid_edge_threshold_m,
            invert_depth=invert_depth,
            log=typer.echo,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    frame_index: Annotated[int | None, typer.Option("--frame-index", help="Frame index to reconstruct. Default = middle frame.")] = None,
    depth_scale: Annotated[float, typer.Option("--depth-scale", help="Multiply predicted depth by this scalar. 0 = auto (target median 0.05 m).")] = 0.0,
    min_depth_m: Annotated[float | None, typer.Option("--min-depth-m", help="Lower bound on depth (meters). Default: auto (0.0).")] = None,
    max_depth_m: Annotated[float | None, typer.Option("--max-depth-m", help="Upper bound on depth (meters). Default: auto from scaled depth stats.")] = None,
    downsample_factor: Annotated[int, typer.Option("--downsample", help="Use every Nth pixel when unprojecting.")] = 1,
    mesh_method: Annotated[str, typer.Option("--mesh-method", help="grid | poisson | ball_pivoting")] = "grid",
    poisson_depth: Annotated[int, typer.Option("--poisson-depth")] = 8,
    grid_edge_threshold_m: Annotated[float | None, typer.Option("--grid-edge-threshold-m", help="Skip triangles crossing depth jumps larger than this (meters). Default: auto from scaled depth stats.")] = None,
    invert_depth: Annotated[bool, typer.Option("--invert-depth/--no-invert-depth", help="Treat model output as disparity (1/depth). Default: True (DA3-LARGE-1.1 output is disparity-like for close-ups).")] = True,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(config, frame_index, depth_scale, min_depth_m, max_depth_m, downsample_factor, mesh_method, poisson_depth, grid_edge_threshold_m, invert_depth)


@app.command("run")
def run_command(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    frame_index: Annotated[int | None, typer.Option("--frame-index")] = None,
    depth_scale: Annotated[float, typer.Option("--depth-scale")] = 0.0,
    min_depth_m: Annotated[float | None, typer.Option("--min-depth-m")] = None,
    max_depth_m: Annotated[float | None, typer.Option("--max-depth-m")] = None,
    downsample_factor: Annotated[int, typer.Option("--downsample")] = 1,
    mesh_method: Annotated[str, typer.Option("--mesh-method")] = "grid",
    poisson_depth: Annotated[int, typer.Option("--poisson-depth")] = 8,
    grid_edge_threshold_m: Annotated[float | None, typer.Option("--grid-edge-threshold-m")] = None,
    invert_depth: Annotated[bool, typer.Option("--invert-depth/--no-invert-depth")] = True,
) -> None:
    _run(config, frame_index, depth_scale, min_depth_m, max_depth_m, downsample_factor, mesh_method, poisson_depth, grid_edge_threshold_m, invert_depth)


if __name__ == "__main__":
    app()
