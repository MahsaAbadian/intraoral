"""
Browser viewer for a fitted 3D Gaussian Splatting scene.

Loads ``gaussians.ply`` (produced by ``scripts/run_pipeline_gsplat.py``)
and serves a `viser <https://github.com/nerfstudio-project/viser>`_
WebSocket scene on a configurable port. Open
``http://<host>:<port>`` in any browser to orbit/zoom.

Example:

    python scripts/viewer_gsplat.py show \\
        --checkpoint outputs/gsplat_run/stage2_vggt_init/gaussians.ply \\
        --port 8080

The same ``.ply`` is also drop-in-compatible with web viewers like
SuperSplat (https://playcanvas.com/supersplat/editor) and
antimatter15/splat — use those for a zero-install demo.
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

from tooth3d.splatting.viewer import serve_viewer


app = typer.Typer(add_completion=False, no_args_is_help=False)


def _show(checkpoint: Path, port: int, bg: str) -> None:
    if not checkpoint.is_file():
        raise typer.BadParameter(f"Checkpoint not found: {checkpoint}")

    parts = [p.strip() for p in bg.split(",")]
    if len(parts) != 3:
        raise typer.BadParameter("--bg must be 'r,g,b' in [0, 1]")
    try:
        background = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise typer.BadParameter("--bg values must be floats") from exc

    serve_viewer(checkpoint, port=port, background=background)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    checkpoint: Annotated[
        Path,
        typer.Option(
            "--checkpoint",
            help="Path to a gaussians.ply produced by run_pipeline_gsplat.py",
        ),
    ] = Path("outputs/gsplat_run/stage2_vggt_init/gaussians.ply"),
    port: Annotated[int, typer.Option("--port")] = 8080,
    bg: Annotated[
        str,
        typer.Option("--bg", help="Background color as r,g,b in [0, 1] (default 0.05,0.05,0.05)"),
    ] = "0.05,0.05,0.05",
) -> None:
    """Serve an interactive viser viewer until Ctrl-C."""
    if ctx.invoked_subcommand is None:
        _show(checkpoint, port, bg)


@app.command("show")
def show_command(
    checkpoint: Annotated[Path, typer.Option("--checkpoint")] = Path("outputs/gsplat_run/stage2_vggt_init/gaussians.ply"),
    port: Annotated[int, typer.Option("--port")] = 8080,
    bg: Annotated[str, typer.Option("--bg")] = "0.05,0.05,0.05",
) -> None:
    _show(checkpoint, port, bg)


if __name__ == "__main__":
    app()
