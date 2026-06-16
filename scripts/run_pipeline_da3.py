"""
Multi-view 3D reconstruction CLI for Depth Anything 3 (DA3).

This is a thin Typer wrapper around
:func:`tooth3d.pipeline.multiview_runner.run_multiview_pipeline`, which is
model-agnostic and works with any registered multi-view depth model.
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

from tooth3d.pipeline.multiview_runner import run_multiview_pipeline

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = "configs/depth_anything_v3.yaml"


def _run(
    config_path: str,
    max_views: int,
    depth_scale: float,
    depth_trunc_m: float | None,
    voxel_length: float | None,
    sdf_trunc: float | None,
    invert_depth: bool | None,
) -> None:
    try:
        run_multiview_pipeline(
            config_path,
            max_views=max_views,
            depth_scale=depth_scale,
            depth_trunc_m=depth_trunc_m,
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            invert_depth=invert_depth,
            log=typer.echo,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    max_views: Annotated[int, typer.Option("--max-views", help="Max frames to feed the model in one batch.")] = 24,
    depth_scale: Annotated[float, typer.Option("--depth-scale", help="Multiply predicted depth by this. 0 = auto (target median 0.05 m).")] = 0.0,
    depth_trunc_m: Annotated[float | None, typer.Option("--depth-trunc-m", help="TSDF truncation distance. Default: auto.")] = None,
    voxel_length: Annotated[float | None, typer.Option("--voxel-length", help="TSDF voxel size in meters. Default: auto.")] = None,
    sdf_trunc: Annotated[float | None, typer.Option("--sdf-trunc", help="TSDF SDF truncation. Default: auto.")] = None,
    invert_depth: Annotated[bool | None, typer.Option("--invert-depth/--no-invert-depth", help="Treat model output as disparity (1/depth). Default: read from YAML reconstruction.invert_depth.")] = None,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(config, max_views, depth_scale, depth_trunc_m, voxel_length, sdf_trunc, invert_depth)


@app.command("run")
def run_command(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    max_views: Annotated[int, typer.Option("--max-views")] = 24,
    depth_scale: Annotated[float, typer.Option("--depth-scale")] = 0.0,
    depth_trunc_m: Annotated[float | None, typer.Option("--depth-trunc-m")] = None,
    voxel_length: Annotated[float | None, typer.Option("--voxel-length")] = None,
    sdf_trunc: Annotated[float | None, typer.Option("--sdf-trunc")] = None,
    invert_depth: Annotated[bool | None, typer.Option("--invert-depth/--no-invert-depth")] = None,
) -> None:
    _run(config, max_views, depth_scale, depth_trunc_m, voxel_length, sdf_trunc, invert_depth)


if __name__ == "__main__":
    app()
