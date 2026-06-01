"""
Bulk-render the Teeth3DS dataset into (RGB, depth, K, E) tuples on disk.

Usage:

    python tools/render_synthetic_dataset.py run \\
        --teeth3ds-root data/teeth3ds \\
        --output-root   data/synth_teeth3ds \\
        --views-per-mesh 50 \\
        --image-size 518

Layout written:

    data/synth_teeth3ds/
        index.json                       # split + per-sample metadata
        train/
            <patient_id>_<jaw>_<view_idx>.npz
            ...
        val/
        test/

Each .npz file contains:
    rgb:        [H, W, 3] uint8
    depth_mm:   [H, W]    float32, 0 where background
    K:          [3, 3]    float32
    extrinsic:  [3, 4]    float32 (world-to-camera, OpenCV)
    patient_id: bytes
    jaw:        bytes ("upper" / "lower")
    view_idx:   int32
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.synthetic_data.camera_trajectories import generate_intraoral_views
from tooth3d.synthetic_data.label_colorizer import colorize_by_label
from tooth3d.synthetic_data.synth_renderer import IntraoralRenderer
from tooth3d.synthetic_data.teeth3ds import iter_teeth3ds_scans


app = typer.Typer(add_completion=False, no_args_is_help=True)


def _split_for_patient(patient_id: str, train_frac: float, val_frac: float) -> str:
    """
    Deterministic split: SHA1(patient_id) -> [0, 1) -> bucket.
    Guarantees the same patient always lands in the same split.
    """
    h = hashlib.sha1(patient_id.encode("utf-8")).digest()
    bucket = int.from_bytes(h[:8], "big") / float(1 << 64)
    if bucket < train_frac:
        return "train"
    if bucket < train_frac + val_frac:
        return "val"
    return "test"


@app.command()
def run(
    teeth3ds_root: Annotated[str, typer.Option("--teeth3ds-root")] = "data/teeth3ds",
    output_root: Annotated[str, typer.Option("--output-root")] = "data/synth_teeth3ds",
    views_per_mesh: Annotated[int, typer.Option("--views-per-mesh")] = 50,
    image_size: Annotated[int, typer.Option("--image-size")] = 518,
    train_frac: Annotated[float, typer.Option("--train-frac")] = 0.8,
    val_frac: Annotated[float, typer.Option("--val-frac")] = 0.1,
    max_patients: Annotated[int | None, typer.Option("--max-patients", help="Limit for smoke tests")] = None,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    platform: Annotated[str | None, typer.Option("--platform", help="PYOPENGL_PLATFORM override: egl | osmesa | (default)")] = None,
) -> None:
    """Render the full dataset."""
    teeth3ds_root_path = Path(teeth3ds_root)
    output_root_path = Path(output_root)

    if not teeth3ds_root_path.is_dir():
        raise typer.BadParameter(f"Teeth3DS root not found: {teeth3ds_root_path}")

    for split in ("train", "val", "test"):
        (output_root_path / split).mkdir(parents=True, exist_ok=True)

    if platform is not None:
        os.environ["PYOPENGL_PLATFORM"] = platform

    index: list[dict] = []
    n_rendered = 0
    n_skipped = 0

    with IntraoralRenderer(image_size=(image_size, image_size)) as renderer:
        scans_iter = iter_teeth3ds_scans(teeth3ds_root_path)
        patient_seen: set[str] = set()
        for scan_idx, scan in enumerate(scans_iter):
            if max_patients is not None and len(patient_seen) >= max_patients and scan.patient_id not in patient_seen:
                continue
            patient_seen.add(scan.patient_id)

            split = _split_for_patient(scan.patient_id, train_frac, val_frac)
            split_dir = output_root_path / split

            try:
                vertex_colors = colorize_by_label(
                    scan.labels,
                    instances=scan.instances,
                    seed=seed + scan_idx,
                )
                views = generate_intraoral_views(
                    scan.vertices,
                    num_views=views_per_mesh,
                    image_size=(image_size, image_size),
                    seed=seed + scan_idx,
                )
            except Exception as exc:
                typer.echo(f"[skip] {scan.patient_id} {scan.jaw}: {exc}", err=True)
                n_skipped += 1
                continue

            for view_idx, view in enumerate(views):
                try:
                    frame = renderer.render(
                        scan.vertices,
                        scan.faces,
                        vertex_colors,
                        view,
                        light_jitter_seed=seed + scan_idx * 1000 + view_idx,
                    )
                except Exception as exc:
                    typer.echo(
                        f"[skip-view] {scan.patient_id} {scan.jaw} view {view_idx}: {exc}",
                        err=True,
                    )
                    n_skipped += 1
                    continue

                fname = f"{scan.patient_id}_{scan.jaw}_{view_idx:03d}.npz"
                out_path = split_dir / fname
                np.savez_compressed(
                    out_path,
                    rgb=frame.rgb,
                    depth_mm=frame.depth,
                    K=frame.K,
                    extrinsic=frame.extrinsic,
                    patient_id=np.bytes_(scan.patient_id),
                    jaw=np.bytes_(scan.jaw),
                    view_idx=np.int32(view_idx),
                )
                index.append(
                    {
                        "path": str(out_path.relative_to(output_root_path)),
                        "split": split,
                        "patient_id": scan.patient_id,
                        "jaw": scan.jaw,
                        "view_idx": view_idx,
                    }
                )
                n_rendered += 1

            if n_rendered % 50 == 0:
                typer.echo(f"[prog] rendered={n_rendered} skipped={n_skipped}")

    (output_root_path / "index.json").write_text(json.dumps(index, indent=2))
    typer.echo(f"[done] rendered={n_rendered} skipped={n_skipped} -> {output_root_path}")


@app.command()
def smoke(
    teeth3ds_root: Annotated[str, typer.Option("--teeth3ds-root")] = "data/teeth3ds",
    output_root: Annotated[str, typer.Option("--output-root")] = "outputs/synth_smoke",
    num_patients: Annotated[int, typer.Option("--num-patients")] = 2,
    views_per_mesh: Annotated[int, typer.Option("--views-per-mesh")] = 4,
    image_size: Annotated[int, typer.Option("--image-size")] = 518,
) -> None:
    """Render a tiny preview set you can eyeball before the full run."""
    teeth3ds_root_path = Path(teeth3ds_root)
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)

    from PIL import Image

    rendered = 0
    seen: set[str] = set()
    with IntraoralRenderer(image_size=(image_size, image_size)) as renderer:
        for scan in iter_teeth3ds_scans(teeth3ds_root_path):
            if scan.patient_id in seen and len(seen) > num_patients:
                break
            if len(seen) >= num_patients and scan.patient_id not in seen:
                continue
            seen.add(scan.patient_id)

            vertex_colors = colorize_by_label(scan.labels, instances=scan.instances, seed=0)
            views = generate_intraoral_views(
                scan.vertices,
                num_views=views_per_mesh,
                image_size=(image_size, image_size),
                seed=0,
            )
            for view_idx, view in enumerate(views):
                frame = renderer.render(
                    scan.vertices, scan.faces, vertex_colors, view, light_jitter_seed=view_idx
                )
                stem = f"{scan.patient_id}_{scan.jaw}_{view_idx:02d}"
                Image.fromarray(frame.rgb).save(output_root_path / f"{stem}_rgb.png")
                depth_vis = frame.depth.copy()
                finite = depth_vis[depth_vis > 0]
                if finite.size > 0:
                    lo, hi = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
                    depth_vis = np.clip((depth_vis - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
                Image.fromarray((depth_vis * 255).astype(np.uint8)).save(
                    output_root_path / f"{stem}_depth.png"
                )
                rendered += 1
    typer.echo(f"[smoke] wrote {rendered} preview pairs to {output_root_path}")


if __name__ == "__main__":
    app()
