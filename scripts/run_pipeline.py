from __future__ import annotations

from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.config import load_config
from tooth3d.fusion.legacy_tsdf import TSDFSettings, reconstruct_tsdf
from tooth3d.io.input_loader import load_frames
from tooth3d.models.registry import build_depth_model
from tooth3d.pipeline.depth_runner import run_depth_on_frames

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _run_pipeline(config: str) -> None:
    cfg = load_config(config)

    work_dir = Path(cfg.pipeline.work_dir)
    frame_dir = work_dir / "frames"
    depth_dir = work_dir / "depth"
    depth_vis_dir = work_dir / "depth_vis"
    recon_dir = work_dir / "reconstruction"
    for directory in (frame_dir, depth_dir, depth_vis_dir, recon_dir):
        directory.mkdir(parents=True, exist_ok=True)

    typer.echo(f"1) Loading frames from: {cfg.pipeline.input_path}")
    frame_paths = load_frames(
        input_path=cfg.pipeline.input_path,
        output_dir=frame_dir,
        frame_stride=cfg.pipeline.frame_stride,
        max_frames=cfg.pipeline.max_frames,
    )
    if not frame_paths:
        raise typer.BadParameter("No frames found. Check pipeline.input_path.")
    typer.echo(f"   Loaded {len(frame_paths)} frames")

    typer.echo("2) Running depth model...")
    model = build_depth_model(cfg.model)
    depth_paths = run_depth_on_frames(
        frame_paths=frame_paths,
        model=model,
        depth_dir=depth_dir,
        vis_dir=depth_vis_dir,
    )
    typer.echo(f"   Generated {len(depth_paths)} depth maps")

    typer.echo("3) Fusing TSDF volume...")
    rec = cfg.pipeline.reconstruction
    settings = TSDFSettings(
        fov_deg=rec.fov_deg,
        min_depth_m=rec.min_depth_m,
        max_depth_m=rec.max_depth_m,
        invert_depth=rec.invert_depth,
        voxel_length=rec.voxel_length,
        sdf_trunc=rec.sdf_trunc,
        depth_trunc_m=rec.depth_trunc_m,
    )
    mesh_path, pcd_path = reconstruct_tsdf(
        frame_paths=frame_paths,
        depth_paths=depth_paths,
        output_dir=recon_dir,
        settings=settings,
    )

    typer.echo("Done.")
    typer.echo(f"- Mesh: {mesh_path}")
    typer.echo(f"- Point Cloud: {pcd_path}")
    typer.echo(f"- Depth previews: {depth_vis_dir}")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: str = typer.Option("configs/depth_anything_v3.yaml", "--config"),
) -> None:
    # Allow direct usage: python scripts/run_pipeline.py --config ...
    if ctx.invoked_subcommand is None:
        _run_pipeline(config)


@app.command("run")
def run_command(
    config: str = typer.Option("configs/depth_anything_v3.yaml", "--config"),
) -> None:
    # Also allow explicit subcommand usage: python scripts/run_pipeline.py run --config ...
    _run_pipeline(config)


if __name__ == "__main__":
    app()

