"""
Quality-gated frame selection for intraoral video.

Instead of keeping every Nth frame (fixed stride), this script scores every
frame and keeps the *best* frame per window of N consecutive frames:

  - sharpness      variance of the Laplacian on a downscaled grayscale frame
                   (low = motion blur)
  - specular_frac  fraction of near-white (blown-out) pixels — saturated
                   specular highlights on enamel / saliva

Frames failing hard quality gates are dropped entirely; among the survivors in
each window, the sharpest frame wins. The output folder plugs directly into the
existing pipelines (run_cut3r.py, VGGT / gsplat configs) as an image-folder
input, replacing their internal frame_stride decoding.

Inspired by Endo3R's uncertainty-aware token filtering (arXiv:2504.03198):
depth estimates from blurry / highly specular frames should not be trusted
equally — here we apply that idea at the cheapest possible level, frame
selection, with no model and no training.

Usage
-----
    source .venv/bin/activate
    python scripts/select_frames.py run \\
        --input data/mouth.mp4 \\
        --output data/mouth_frames_selected \\
        --window 5

    # Inspect scores without writing frames:
    python scripts/select_frames.py run --input data/mouth.mp4 --dry-run

Outputs
-------
    <output>/
        000000.jpg ...      selected frames (original filenames kept for
                            image-folder input)
        selection.json      per-frame scores, gates, and selection manifest
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import typer

ROOT = Path(__file__).resolve().parents[1]

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_INPUT = str(ROOT / "data" / "mouth.mp4")
DEFAULT_OUTPUT = str(ROOT / "data" / "mouth_frames_selected")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

# Width frames are downscaled to before scoring, so sharpness numbers (and the
# thresholds below) are comparable across input resolutions.
SCORE_WIDTH = 640


@dataclass
class FrameScore:
    index: int               # source frame index (video) or sorted position (folder)
    source: str              # source filename, or "" for video frames
    sharpness: float         # variance of Laplacian (higher = sharper)
    specular_frac: float     # fraction of near-white pixels [0, 1]
    passed: bool = False
    selected: bool = False
    drop_reason: str = ""


# ── scoring ───────────────────────────────────────────────────────────────────

def _score_frame(bgr: np.ndarray, specular_pixel_thr: int) -> tuple[float, float]:
    """Return (sharpness, specular_frac) for one BGR frame."""
    h, w = bgr.shape[:2]
    if w > SCORE_WIDTH:
        scale = SCORE_WIDTH / w
        bgr = cv2.resize(bgr, (SCORE_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # A specular blowout is white in all channels — min channel near 255 — which
    # distinguishes it from bright but coloured (e.g. pink gum) regions.
    min_channel = bgr.min(axis=2)
    specular_frac = float((min_channel >= specular_pixel_thr).mean())
    return sharpness, specular_frac


def _score_video(path: Path, specular_pixel_thr: int) -> list[FrameScore]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video {path}")
    scores: list[FrameScore] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        sharp, spec = _score_frame(frame, specular_pixel_thr)
        scores.append(FrameScore(index=idx, source="", sharpness=sharp, specular_frac=spec))
        idx += 1
    cap.release()
    if not scores:
        raise FileNotFoundError(f"No frames decoded from {path}")
    return scores


def _score_folder(path: Path, specular_pixel_thr: int) -> list[FrameScore]:
    files = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No images found in {path}")
    scores: list[FrameScore] = []
    for i, fp in enumerate(files):
        frame = cv2.imread(str(fp))
        if frame is None:
            typer.echo(f"WARNING: could not read {fp}, skipping")
            continue
        sharp, spec = _score_frame(frame, specular_pixel_thr)
        scores.append(FrameScore(index=i, source=fp.name, sharpness=sharp, specular_frac=spec))
    return scores


# ── selection ─────────────────────────────────────────────────────────────────

def _apply_gates(
    scores: list[FrameScore],
    min_sharpness_ratio: float,
    max_specular_frac: float,
) -> float:
    """Mark each frame passed/dropped. Returns the absolute sharpness threshold."""
    median_sharpness = float(np.median([s.sharpness for s in scores]))
    sharpness_thr = min_sharpness_ratio * median_sharpness
    for s in scores:
        reasons = []
        if s.sharpness < sharpness_thr:
            reasons.append(f"blur (sharpness {s.sharpness:.1f} < {sharpness_thr:.1f})")
        if s.specular_frac > max_specular_frac:
            reasons.append(f"specular ({s.specular_frac:.3f} > {max_specular_frac})")
        s.passed = not reasons
        s.drop_reason = "; ".join(reasons)
    return sharpness_thr


def _select_per_window(scores: list[FrameScore], window: int) -> list[FrameScore]:
    """Pick the sharpest passing frame in each window of ``window`` frames."""
    selected: list[FrameScore] = []
    for start in range(0, len(scores), window):
        candidates = [s for s in scores[start : start + window] if s.passed]
        if not candidates:
            continue  # whole window unusable — better a gap than a bad frame
        best = max(candidates, key=lambda s: s.sharpness)
        best.selected = True
        selected.append(best)
    return selected


def _subsample(selected: list[FrameScore], max_frames: int) -> list[FrameScore]:
    if max_frames <= 0 or len(selected) <= max_frames:
        return selected
    keep_idx = set(np.linspace(0, len(selected) - 1, max_frames).round().astype(int).tolist())
    for i, s in enumerate(selected):
        s.selected = i in keep_idx
    return [s for i, s in enumerate(selected) if i in keep_idx]


# ── output ────────────────────────────────────────────────────────────────────

def _write_video_frames(video: Path, selected: list[FrameScore], out_dir: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    try:
        for out_i, s in enumerate(selected):
            cap.set(cv2.CAP_PROP_POS_FRAMES, s.index)
            ok, frame = cap.read()
            if not ok:
                typer.echo(f"WARNING: failed to re-read frame {s.index}, skipping")
                continue
            name = f"{out_i:06d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            s.source = name
    finally:
        cap.release()


def _copy_folder_frames(input_dir: Path, selected: list[FrameScore], out_dir: Path) -> None:
    for s in selected:
        shutil.copy2(input_dir / s.source, out_dir / s.source)


def _write_manifest(
    out_path: Path,
    *,
    input_path: Path,
    params: dict,
    sharpness_thr: float,
    scores: list[FrameScore],
    selected: list[FrameScore],
) -> None:
    n_pass = sum(s.passed for s in scores)
    manifest = {
        "input": str(input_path),
        "params": params,
        "stats": {
            "total_frames": len(scores),
            "passed_gates": n_pass,
            "dropped": len(scores) - n_pass,
            "selected": len(selected),
            "median_sharpness": float(np.median([s.sharpness for s in scores])),
            "sharpness_threshold": sharpness_thr,
        },
        "selected": [asdict(s) for s in selected],
        "all_frames": [asdict(s) for s in scores],
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    typer.echo(f"Saved manifest → {out_path}")


# ── core ──────────────────────────────────────────────────────────────────────

def _run(
    input_path: Path,
    output_dir: Path,
    *,
    window: int,
    max_frames: int,
    min_sharpness_ratio: float,
    max_specular_frac: float,
    specular_pixel_thr: int,
    dry_run: bool,
) -> None:
    input_path = input_path if input_path.is_absolute() else ROOT / input_path
    output_dir = output_dir if output_dir.is_absolute() else ROOT / output_dir

    is_video = input_path.is_file() and input_path.suffix.lower() in VIDEO_EXTENSIONS
    if not is_video and not input_path.is_dir():
        raise typer.BadParameter(
            f"{input_path} is neither a known video file nor an image folder."
        )

    typer.echo(f"Input:  {input_path} ({'video' if is_video else 'image folder'})")
    typer.echo(f"Scoring frames (downscaled to {SCORE_WIDTH}px wide) …")
    scores = (
        _score_video(input_path, specular_pixel_thr)
        if is_video
        else _score_folder(input_path, specular_pixel_thr)
    )

    sharpness_thr = _apply_gates(scores, min_sharpness_ratio, max_specular_frac)
    n_blur = sum("blur" in s.drop_reason for s in scores)
    n_spec = sum("specular" in s.drop_reason for s in scores)
    n_pass = sum(s.passed for s in scores)

    sharp_all = np.array([s.sharpness for s in scores])
    spec_all = np.array([s.specular_frac for s in scores])
    typer.echo(
        f"Scored {len(scores)} frames | "
        f"sharpness p10/p50/p90 = {np.percentile(sharp_all, 10):.1f}/"
        f"{np.percentile(sharp_all, 50):.1f}/{np.percentile(sharp_all, 90):.1f} | "
        f"specular_frac p10/p50/p90 = {np.percentile(spec_all, 10):.3f}/"
        f"{np.percentile(spec_all, 50):.3f}/{np.percentile(spec_all, 90):.3f}"
    )
    typer.echo(
        f"Gates: sharpness ≥ {sharpness_thr:.1f} "
        f"({min_sharpness_ratio} × median), specular_frac ≤ {max_specular_frac} → "
        f"{n_pass}/{len(scores)} pass (blur-dropped: {n_blur}, specular-dropped: {n_spec})"
    )
    if n_pass == 0:
        raise typer.BadParameter(
            "No frames pass the quality gates. Relax --min-sharpness-ratio or "
            "--max-specular-frac."
        )

    selected = _select_per_window(scores, window)
    selected = _subsample(selected, max_frames)
    empty_windows = -(-len(scores) // window) - sum(
        1 for start in range(0, len(scores), window)
        if any(s.passed for s in scores[start : start + window])
    )
    typer.echo(
        f"Selected {len(selected)} frames (window={window}"
        + (f", capped at max_frames={max_frames}" if max_frames > 0 else "")
        + (f", {empty_windows} windows had no usable frame" if empty_windows else "")
        + ")"
    )

    if dry_run:
        typer.echo("Dry run — not writing frames.")
        typer.echo(f"{'idx':>6}  {'sharpness':>10}  {'specular':>9}  status")
        for s in scores:
            status = "SELECTED" if s.selected else ("pass" if s.passed else s.drop_reason)
            typer.echo(f"{s.index:>6}  {s.sharpness:>10.1f}  {s.specular_frac:>9.3f}  {status}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if is_video:
        _write_video_frames(input_path, selected, output_dir)
    else:
        _copy_folder_frames(input_path, selected, output_dir)
    typer.echo(f"Wrote {len(selected)} frames → {output_dir}")

    _write_manifest(
        output_dir / "selection.json",
        input_path=input_path,
        params={
            "window": window,
            "max_frames": max_frames,
            "min_sharpness_ratio": min_sharpness_ratio,
            "max_specular_frac": max_specular_frac,
            "specular_pixel_thr": specular_pixel_thr,
            "score_width": SCORE_WIDTH,
        },
        sharpness_thr=sharpness_thr,
        scores=scores,
        selected=selected,
    )
    typer.echo("Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

_INPUT_OPT = typer.Option("--input", help="Video file or image folder.")
_OUTPUT_OPT = typer.Option("--output", help="Folder for selected frames + selection.json.")
_WINDOW_OPT = typer.Option(
    "--window",
    help="Window size: keep the sharpest passing frame per N consecutive frames "
    "(replaces a fixed frame_stride of N).",
)
_MAX_FRAMES_OPT = typer.Option(
    "--max-frames", help="Uniformly subsample the selection to at most N frames (0 = no cap)."
)
_MIN_SHARP_OPT = typer.Option(
    "--min-sharpness-ratio",
    help="Drop frames with sharpness below RATIO × median sharpness of the whole input.",
)
_MAX_SPEC_OPT = typer.Option(
    "--max-specular-frac",
    help="Drop frames where more than this fraction of pixels is blown-out white.",
)
_SPEC_THR_OPT = typer.Option(
    "--specular-pixel-thr",
    help="A pixel counts as specular when min(B,G,R) ≥ this value (0–255).",
)
_DRY_RUN_OPT = typer.Option("--dry-run", help="Score and report only; write nothing.")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    input_path: Annotated[Path, _INPUT_OPT] = Path(DEFAULT_INPUT),
    output_dir: Annotated[Path, _OUTPUT_OPT] = Path(DEFAULT_OUTPUT),
    window: Annotated[int, _WINDOW_OPT] = 5,
    max_frames: Annotated[int, _MAX_FRAMES_OPT] = 0,
    min_sharpness_ratio: Annotated[float, _MIN_SHARP_OPT] = 0.5,
    max_specular_frac: Annotated[float, _MAX_SPEC_OPT] = 0.10,
    specular_pixel_thr: Annotated[int, _SPEC_THR_OPT] = 240,
    dry_run: Annotated[bool, _DRY_RUN_OPT] = False,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(
            input_path,
            output_dir,
            window=window,
            max_frames=max_frames,
            min_sharpness_ratio=min_sharpness_ratio,
            max_specular_frac=max_specular_frac,
            specular_pixel_thr=specular_pixel_thr,
            dry_run=dry_run,
        )


@app.command("run")
def run_command(
    input_path: Annotated[Path, _INPUT_OPT] = Path(DEFAULT_INPUT),
    output_dir: Annotated[Path, _OUTPUT_OPT] = Path(DEFAULT_OUTPUT),
    window: Annotated[int, _WINDOW_OPT] = 5,
    max_frames: Annotated[int, _MAX_FRAMES_OPT] = 0,
    min_sharpness_ratio: Annotated[float, _MIN_SHARP_OPT] = 0.5,
    max_specular_frac: Annotated[float, _MAX_SPEC_OPT] = 0.10,
    specular_pixel_thr: Annotated[int, _SPEC_THR_OPT] = 240,
    dry_run: Annotated[bool, _DRY_RUN_OPT] = False,
) -> None:
    _run(
        input_path,
        output_dir,
        window=window,
        max_frames=max_frames,
        min_sharpness_ratio=min_sharpness_ratio,
        max_specular_frac=max_specular_frac,
        specular_pixel_thr=specular_pixel_thr,
        dry_run=dry_run,
    )


if __name__ == "__main__":
    app()
