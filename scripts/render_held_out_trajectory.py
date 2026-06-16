"""
Render a smooth "phone-style" trajectory of a held-out Teeth3DS patient.

Used as the data source for Stages 1-2 of the 3DGS plan (vanilla baseline
and VGGT-init A/B). The output is a flat folder of ``.npz`` files in the
exact layout :mod:`tooth3d.splatting.dataset.from_synthetic_render_dir`
expects.

Usage:

    python scripts/render_held_out_trajectory.py run \\
        --teeth3ds-root data/teeth3ds \\
        --output-root   data/gsplat_eval \\
        --num-views     80 \\
        --image-size    518

The script picks the lexicographically first patient whose deterministic
SHA1 hash puts them in the `test` split (matching the same hash used by
``tools/render_synthetic_dataset.py``). Pass ``--patient-id`` to force a
specific id.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.synthetic_data.camera_trajectories import generate_intraoral_trajectory
from tooth3d.synthetic_data.label_colorizer import colorize_by_label
from tooth3d.synthetic_data.synth_renderer import IntraoralRenderer
from tooth3d.synthetic_data.teeth3ds import iter_teeth3ds_scans


app = typer.Typer(add_completion=False, no_args_is_help=False)


def _split_for_patient(patient_id: str, train_frac: float, val_frac: float) -> str:
    """Same deterministic split used by tools/render_synthetic_dataset.py."""
    h = hashlib.sha1(patient_id.encode("utf-8")).digest()
    bucket = int.from_bytes(h[:8], "big") / float(1 << 64)
    if bucket < train_frac:
        return "train"
    if bucket < train_frac + val_frac:
        return "val"
    return "test"


def _run(
    teeth3ds_root: str,
    output_root: str,
    num_views: int,
    image_size: int,
    patient_id: str,
    jaw: str,
    train_frac: float,
    val_frac: float,
    seed: int,
) -> None:
    teeth3ds_root_path = Path(teeth3ds_root)
    if not teeth3ds_root_path.is_dir():
        raise typer.BadParameter(f"Teeth3DS root not found: {teeth3ds_root_path}")

    selected = None
    for scan in iter_teeth3ds_scans(teeth3ds_root_path):
        if patient_id:
            if scan.patient_id != patient_id:
                continue
        else:
            if _split_for_patient(scan.patient_id, train_frac, val_frac) != "test":
                continue
        if jaw and scan.jaw != jaw:
            continue
        selected = scan
        break

    if selected is None:
        msg = (
            f"No scan matched (patient_id={patient_id!r}, jaw={jaw!r}). "
            "Confirm data/teeth3ds is populated and that the patient lands in "
            "the `test` split (or pass --patient-id explicitly)."
        )
        raise typer.BadParameter(msg)

    typer.echo(f"[render] patient={selected.patient_id} jaw={selected.jaw}")

    out_dir = Path(output_root) / f"{selected.patient_id}_{selected.jaw}"
    out_dir.mkdir(parents=True, exist_ok=True)

    vertex_colors = colorize_by_label(
        selected.labels, instances=selected.instances, seed=seed
    )
    views = generate_intraoral_trajectory(
        selected.vertices,
        num_views=num_views,
        image_size=(image_size, image_size),
        jitter_seed=seed,
    )

    metadata: list[dict] = []
    with IntraoralRenderer(image_size=(image_size, image_size)) as renderer:
        for i, view in enumerate(views):
            frame = renderer.render(
                selected.vertices,
                selected.faces,
                vertex_colors,
                view,
                light_jitter_seed=seed + i,
            )
            fname = f"{selected.patient_id}_{selected.jaw}_{i:03d}.npz"
            out_path = out_dir / fname
            np.savez_compressed(
                out_path,
                rgb=frame.rgb,
                depth_mm=frame.depth,
                K=frame.K,
                extrinsic=frame.extrinsic,
                patient_id=np.bytes_(selected.patient_id),
                jaw=np.bytes_(selected.jaw),
                view_idx=np.int32(i),
            )
            metadata.append(
                {
                    "path": str(out_path.relative_to(Path(output_root))),
                    "patient_id": selected.patient_id,
                    "jaw": selected.jaw,
                    "view_idx": i,
                }
            )

    (out_dir / "trajectory.json").write_text(
        json.dumps(
            {
                "patient_id": selected.patient_id,
                "jaw": selected.jaw,
                "num_views": num_views,
                "image_size": image_size,
                "samples": metadata,
            },
            indent=2,
        )
    )
    typer.echo(f"[done] rendered {num_views} views -> {out_dir}")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    teeth3ds_root: Annotated[str, typer.Option("--teeth3ds-root")] = "data/teeth3ds",
    output_root: Annotated[str, typer.Option("--output-root")] = "data/gsplat_eval",
    num_views: Annotated[int, typer.Option("--num-views")] = 80,
    image_size: Annotated[int, typer.Option("--image-size")] = 518,
    patient_id: Annotated[str, typer.Option("--patient-id", help="Force a specific patient id; default = first test-split patient")] = "",
    jaw: Annotated[str, typer.Option("--jaw", help="upper | lower (default = upper)")] = "upper",
    train_frac: Annotated[float, typer.Option("--train-frac")] = 0.8,
    val_frac: Annotated[float, typer.Option("--val-frac")] = 0.1,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    """Render one held-out patient as a smooth-trajectory video."""
    if ctx.invoked_subcommand is None:
        _run(teeth3ds_root, output_root, num_views, image_size, patient_id, jaw, train_frac, val_frac, seed)


@app.command("preview")
def preview_command(
    npz_dir: Annotated[Path, typer.Option("--npz-dir", help="Folder of .npz files written by `run`.")] = Path("data/gsplat_eval"),
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Where to dump RGB + depth PNGs. Defaults to <npz-dir>/_preview/."),
    ] = None,
    stride: Annotated[int, typer.Option("--stride", help="Only dump every Nth view (1 = all).")] = 1,
) -> None:
    """Dump RGB + colorized-depth PNGs from a folder of rendered .npz files."""
    from PIL import Image

    if not npz_dir.is_dir():
        raise typer.BadParameter(f"--npz-dir not found: {npz_dir}")

    # If npz_dir itself contains no .npz, descend into the first subfolder that does.
    npz_files = sorted(p for p in npz_dir.glob("*.npz"))
    if not npz_files:
        candidates = sorted(d for d in npz_dir.iterdir() if d.is_dir() and any(d.glob("*.npz")))
        if not candidates:
            raise typer.BadParameter(f"No .npz files under {npz_dir}")
        if len(candidates) > 1:
            typer.echo(f"[preview] multiple patient dirs found; using {candidates[0].name}")
        npz_dir = candidates[0]
        npz_files = sorted(npz_dir.glob("*.npz"))

    out = output_dir if output_dir is not None else npz_dir / "_preview"
    out.mkdir(parents=True, exist_ok=True)

    npz_files = npz_files[::max(1, stride)]
    typer.echo(f"[preview] dumping {len(npz_files)} views from {npz_dir} -> {out}")
    for p in npz_files:
        with np.load(p) as data:
            rgb = np.asarray(data["rgb"], dtype=np.uint8)
            depth = np.asarray(data["depth_mm"], dtype=np.float32)
        stem = p.stem
        Image.fromarray(rgb).save(out / f"{stem}_rgb.png")

        # Colorize depth: percentile-clip foreground, write 8-bit grayscale PNG.
        fg = depth[depth > 0]
        if fg.size > 0:
            lo, hi = float(np.percentile(fg, 2)), float(np.percentile(fg, 98))
            vis = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            vis[depth <= 0] = 0.0
        else:
            vis = np.zeros_like(depth)
        Image.fromarray((vis * 255).astype(np.uint8)).save(out / f"{stem}_depth.png")
    typer.echo(f"[done] {len(npz_files)} preview pairs -> {out}")


@app.command("run")
def run_command(
    teeth3ds_root: Annotated[str, typer.Option("--teeth3ds-root")] = "data/teeth3ds",
    output_root: Annotated[str, typer.Option("--output-root")] = "data/gsplat_eval",
    num_views: Annotated[int, typer.Option("--num-views")] = 80,
    image_size: Annotated[int, typer.Option("--image-size")] = 518,
    patient_id: Annotated[str, typer.Option("--patient-id")] = "",
    jaw: Annotated[str, typer.Option("--jaw")] = "upper",
    train_frac: Annotated[float, typer.Option("--train-frac")] = 0.8,
    val_frac: Annotated[float, typer.Option("--val-frac")] = 0.1,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    _run(teeth3ds_root, output_root, num_views, image_size, patient_id, jaw, train_frac, val_frac, seed)


if __name__ == "__main__":
    app()
