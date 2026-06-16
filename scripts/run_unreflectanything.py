"""
Remove specular highlights from intraoral images using UnReflectAnything.

Processes every image in an input folder and writes diffuse (highlight-free)
copies to a separate output folder, preserving filenames for downstream
multi-view pipelines (VGGT-Omega, MASt3R, etc.).

Usage
-----
    # UnReflectAnything pins numpy 2.x / torch 2.9 — keep it OUT of the shared
    # .venv. Use its own venv:
    bash scripts/setup_unreflectanything.sh
    source .venv-unreflect/bin/activate

    python scripts/run_unreflectanything.py run \\
        --input data/mouth_images \\
        --output data/mouth_images_diffuse

    # Then run VGGT on the despecularized frames:
    python scripts/run_pipeline_vggt_omega.py run \\
        --config configs/vggt_omega_mouth_diffuse.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import torch
import typer
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.io.input_loader import IMAGE_EXTENSIONS

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_INPUT = str(ROOT / "data" / "mouth_images")
DEFAULT_OUTPUT = str(ROOT / "data" / "mouth_images_diffuse")


def _list_images(folder: Path) -> list[Path]:
    paths = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise typer.BadParameter(f"No images found in {folder}")
    return paths


def _resolve_device(device: str | None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _run(
    input_dir: Path,
    output_dir: Path,
    *,
    device: str | None,
    batch_size: int,
    threshold: float,
    dilation: int,
) -> None:
    try:
        import unreflectanything as unreflect
    except ImportError as exc:
        raise typer.BadParameter(
            "unreflectanything is not installed. Run: pip install unreflectanything"
        ) from exc

    typer.echo("Checking / downloading model weights (cached after first run)...")
    unreflect.download("weights")

    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    images = _list_images(input_dir)
    resolved_device = _resolve_device(device)
    typer.echo(f"Input:  {input_dir} ({len(images)} images)")
    typer.echo(f"Output: {output_dir}")
    typer.echo(f"Device: {resolved_device}")

    # strict=False: checkpoint DINOv3 keys use an older naming scheme; the
    # frozen backbone is loaded from Hugging Face separately at model init.
    typer.echo("Loading UnReflectAnything model...")
    mdl = unreflect.model(pretrained=True, strict=False, device=resolved_device)
    mdl.eval()

    for batch_start in tqdm(
        range(0, len(images), batch_size),
        desc="UnReflectAnything",
    ):
        batch_paths = images[batch_start : batch_start + batch_size]
        originals: list[tuple[int, int]] = []
        tensors: list[torch.Tensor] = []
        for src in batch_paths:
            pil = Image.open(src).convert("RGB")
            originals.append(pil.size[::-1])  # (H, W)
            tensors.append(TF.to_tensor(pil))

        batch = torch.stack(tensors).to(mdl.device)
        with torch.no_grad():
            diffuse = mdl(batch, threshold=threshold, dilation=dilation)

        for src, (orig_h, orig_w), pred in zip(batch_paths, originals, diffuse):
            dst = output_dir / src.name
            tensor = pred.cpu()
            if tensor.shape[-2:] != (orig_h, orig_w):
                tensor = TF.resize(tensor, [orig_h, orig_w], antialias=True)
            TF.to_pil_image(tensor.clamp(0.0, 1.0)).save(dst)

    typer.echo(f"Done. Diffuse images saved to {output_dir}")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    input_dir: Annotated[
        Path,
        typer.Option("--input", help="Folder of RGB images with specular highlights."),
    ] = Path(DEFAULT_INPUT),
    output_dir: Annotated[
        Path,
        typer.Option("--output", help="Folder for diffuse (highlight-free) copies."),
    ] = Path(DEFAULT_OUTPUT),
    device: Annotated[
        str | None,
        typer.Option("--device", help="Force device: cuda, mps, or cpu. Default: auto."),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="Images per forward pass."),
    ] = 2,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold",
            help="Highlight mask threshold (lower = more aggressive removal).",
        ),
    ] = 0.3,
    dilation: Annotated[
        int,
        typer.Option("--dilation", help="Mask dilation in pixels."),
    ] = 40,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(
            input_dir,
            output_dir,
            device=device,
            batch_size=batch_size,
            threshold=threshold,
            dilation=dilation,
        )


@app.command("run")
def run_command(
    input_dir: Annotated[Path, typer.Option("--input")] = Path(DEFAULT_INPUT),
    output_dir: Annotated[Path, typer.Option("--output")] = Path(DEFAULT_OUTPUT),
    device: Annotated[str | None, typer.Option("--device")] = None,
    batch_size: Annotated[int, typer.Option("--batch-size")] = 2,
    threshold: Annotated[float, typer.Option("--threshold")] = 0.3,
    dilation: Annotated[int, typer.Option("--dilation")] = 40,
) -> None:
    _run(
        input_dir,
        output_dir,
        device=device,
        batch_size=batch_size,
        threshold=threshold,
        dilation=dilation,
    )


if __name__ == "__main__":
    app()
