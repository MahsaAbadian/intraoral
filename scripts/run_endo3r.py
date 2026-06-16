"""
Zero-shot online 3D reconstruction CLI using Endo3R.

Endo3R (MICCAI 2025 Oral) is a DUSt3R-family surgical foundation model trained
on endoscopic video (SCARED / StereoMIS / C3VD / EndoMapper / Cholec80 / …):
wet specular tissue, coaxial lighting, close-up monocular footage — a far
smaller domain gap to intraoral video than natural-scene models like CUT3R.
It predicts globally aligned pointmaps, video depth, camera poses and
intrinsics online via an uncertainty-aware dual-memory mechanism.

This script wraps the upstream demo (third_party/endo3r/demo.py) as a
subprocess, then post-processes its result.npy into the same artifacts the
other pipelines in this repo emit: a confidence-filtered, outlier-removed
world-frame PLY plus per-frame camera poses JSON.

Usage
-----
    source .venv/bin/activate
    python scripts/run_endo3r.py run --config configs/endo3r_mouth.yaml

Outputs
-------
    outputs/endo3r_mouth/
        teeth_points.ply        coloured, world-frame point cloud
        camera_poses.json       per-frame cam-to-world 4x4 + intrinsics
        raw/<seq>/result.npy    upstream dump (pointmaps/conf/poses/depths)
        raw/<seq>/depth/        per-frame depth .npy (upstream)
        raw/<seq>/depth_color/  per-frame depth colourmaps (upstream)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
import yaml

ROOT = Path(__file__).resolve().parents[1]
ENDO3R = ROOT / "third_party" / "endo3r"

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = str(ROOT / "configs" / "endo3r_mouth.yaml")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

# demo.py only understands these (224 -> 224x224, 320 -> 320x256, 512 -> 512x384)
VALID_RESOLUTIONS = {224, 320, 512}


def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _save_ply(path: Path, pts: np.ndarray, colors: np.ndarray) -> None:
    """Write a coloured point cloud as ASCII PLY (Open3D-compatible)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pts)
    if colors.dtype != np.uint8:
        colors = np.clip(colors * 255, 0, 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write(
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        for (x, y, z), (r, g, b) in zip(pts.tolist(), colors.tolist()):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")
    typer.echo(f"Saved {n:,} points → {path}")


def _statistical_outlier_removal(
    pts: np.ndarray, nb_neighbors: int, std_ratio: float
) -> np.ndarray:
    """Keep-mask dropping points far from their local neighbourhood (Open3D SOR)."""
    from scipy.spatial import cKDTree

    n = len(pts)
    if n <= nb_neighbors or nb_neighbors <= 0:
        return np.ones(n, dtype=bool)
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=nb_neighbors + 1, workers=-1)
    mean_dists = dists[:, 1:].mean(axis=1)
    thr = mean_dists.mean() + std_ratio * mean_dists.std()
    return mean_dists <= thr


def _prepare_frames_dir(
    input_path: Path, output_dir: Path, frame_stride: int, max_frames: int
) -> Path:
    """Return a folder of images for demo.py.

    Folder input is passed through untouched (use kf_every for subsampling).
    Video input is decoded with stride/cap into <output_dir>/frames/.
    """
    if input_path.is_dir():
        has_images = any(
            p.suffix.lower() in IMAGE_EXTENSIONS for p in input_path.iterdir()
        )
        if not has_images:
            raise FileNotFoundError(f"No images found in {input_path}")
        return input_path

    if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise FileNotFoundError(
            f"{input_path} is neither an image folder nor a known video file."
        )

    import cv2

    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Reuse previously decoded frames if present (rerun-friendly).
    existing = sorted(frames_dir.glob("*.jpg"))
    if existing:
        typer.echo(f"Reusing {len(existing)} previously decoded frames in {frames_dir}")
        return frames_dir

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video {input_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, frame_stride)
    indices = list(range(0, total, stride))
    if max_frames and len(indices) > max_frames:
        indices = indices[:max_frames]
    saved = 0
    for out_i, fi in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(
            str(frames_dir / f"{out_i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        saved += 1
    cap.release()
    if not saved:
        raise FileNotFoundError(f"No frames decoded from {input_path}")
    typer.echo(
        f"Decoded {saved} frames from video "
        f"(total={total}, stride={stride}, max_frames={max_frames or '∞'}) → {frames_dir}"
    )
    return frames_dir


def _patch_endo3r_raft_cuda() -> None:
    """Move RAFT to CUDA — upstream bug: sf_model stays on CPU, inputs on GPU."""
    model_py = ENDO3R / "dust3r" / "model.py"
    if not model_py.exists():
        return
    src = model_py.read_text()
    needle = "        self.sf_model.requires_grad_(False)\n"
    patch = (
        "        self.sf_model.requires_grad_(False)\n"
        "        if torch.cuda.is_available():\n"
        "            self.sf_model = self.sf_model.cuda()\n"
    )
    if needle in src and patch not in src:
        model_py.write_text(src.replace(needle, patch, 1))
        typer.echo("Patched Endo3R: RAFT sf_model now moves to CUDA")


def _run_demo(
    frames_dir: Path,
    raw_dir: Path,
    ckpt_path: Path,
    *,
    device: str,
    resolution: int,
    kf_every: int,
    offline: bool,
) -> Path:
    """Invoke upstream demo.py; return the path to its result.npy."""
    _patch_endo3r_raft_cuda()
    cmd = [
        sys.executable,
        "demo.py",
        "--demo_path", str(frames_dir),
        "--save_path", str(raw_dir),
        "--ckpt_path", str(ckpt_path),
        "--device", device,
        "--resolution", str(resolution),
        "--kf_every", str(kf_every),
        "--save_result",
    ]
    if offline:
        cmd.append("--offline")
    typer.echo(f"Running upstream demo: {' '.join(cmd[1:])}")
    # cwd = repo root so its relative imports and ./checkpoints/ paths resolve.
    proc = subprocess.run(cmd, cwd=ENDO3R, capture_output=True, text=True)
    if proc.stdout:
        typer.echo(proc.stdout.rstrip())
    if proc.returncode != 0:
        if proc.stderr:
            typer.echo(proc.stderr.rstrip(), err=True)
        raise RuntimeError(
            f"Endo3R demo.py failed (exit {proc.returncode}) — see traceback above."
        )

    # demo.py saves under <save_path>/<basename of demo_path>/
    result = raw_dir / frames_dir.name / "result.npy"
    if not result.exists():
        raise FileNotFoundError(
            f"Upstream demo finished but {result} was not written — check its output above."
        )
    return result


def _postprocess(
    result_path: Path,
    output_dir: Path,
    *,
    min_conf_thr: float,
    outlier_removal: bool,
    sor_nb_neighbors: int,
    sor_std_ratio: float,
) -> None:
    data = np.load(result_path, allow_pickle=True).item()
    pts_all = data["pts_all"]        # [N,H,W,3] world frame (frame-0 coords)
    images_all = data["images_all"]  # [N,H,W,3] in [0,1]
    conf_all = data["conf_all"]      # [N,H,W]
    poses_all = data["poses_all"]    # [N,4,4] cam2world
    intrinsic = data["intrinsic"]    # [3,3]

    n_views = pts_all.shape[0]
    typer.echo(f"Loaded result.npy: {n_views} views, pointmap {pts_all.shape[1:3]}")

    conf_flat = conf_all.reshape(-1)
    pcts = np.percentile(conf_flat, [10, 25, 50, 75, 90])
    typer.echo(
        f"Confidence stats: p10={pcts[0]:.2f} p25={pcts[1]:.2f} p50={pcts[2]:.2f} "
        f"p75={pcts[3]:.2f} p90={pcts[4]:.2f}"
    )
    mask = conf_flat > min_conf_thr
    kept = int(mask.sum())
    typer.echo(
        f"Keeping {kept:,} / {len(conf_flat):,} points "
        f"({100.0 * kept / len(conf_flat):.1f}%) at min_conf_thr={min_conf_thr}"
    )
    if kept < 0.01 * len(conf_flat):
        typer.echo(
            "WARNING: <1% of points kept — lower min_conf_thr "
            "(DUSt3R-family conf starts at 1.0)."
        )

    pts = pts_all.reshape(-1, 3)[mask]
    cols = images_all.reshape(-1, 3)[mask]

    valid = np.isfinite(pts).all(axis=1)
    pts, cols = pts[valid], cols[valid]
    typer.echo(f"Valid points after finite check: {len(pts):,}")

    if outlier_removal and len(pts):
        n_before = len(pts)
        keep = _statistical_outlier_removal(pts, sor_nb_neighbors, sor_std_ratio)
        pts, cols = pts[keep], cols[keep]
        typer.echo(
            f"Statistical outlier removal (k={sor_nb_neighbors}, std_ratio={sor_std_ratio}): "
            f"kept {len(pts):,} / {n_before:,}"
        )

    _save_ply(output_dir / "teeth_points.ply", pts, cols)

    poses = []
    for i in range(n_views):
        poses.append({
            "view": i,
            "focal_px": float(intrinsic[0, 0]),
            "principal_point_px": [float(intrinsic[0, 2]), float(intrinsic[1, 2])],
            "cam2world": poses_all[i].tolist(),
        })
    poses_path = output_dir / "camera_poses.json"
    with open(poses_path, "w") as f:
        json.dump(poses, f, indent=2)
    typer.echo(f"Saved {n_views} camera poses → {poses_path}")


# ── core pipeline ─────────────────────────────────────────────────────────────

def run_endo3r_pipeline(
    config_path: str,
    kf_every: int | None,
    min_conf_thr: float | None,
) -> None:
    cfg = _load_config(config_path)

    input_path = ROOT / cfg["input_path"]
    output_dir = ROOT / cfg["output_dir"]
    ckpt_path = ROOT / cfg.get("ckpt_path", "third_party/endo3r/checkpoints/endo3r.pth")
    device: str = cfg.get("device", "cuda:0")
    resolution: int = int(cfg.get("resolution", 512))
    _kf_every: int = kf_every if kf_every is not None else int(cfg.get("kf_every", 1))
    offline: bool = bool(cfg.get("offline", False))
    frame_stride: int = int(cfg.get("frame_stride", 1))
    max_frames: int = int(cfg.get("max_frames", 0))
    _min_conf_thr: float = (
        min_conf_thr if min_conf_thr is not None else float(cfg.get("min_conf_thr", 1.5))
    )
    outlier_removal: bool = bool(cfg.get("outlier_removal", True))
    sor_nb_neighbors: int = int(cfg.get("sor_nb_neighbors", 20))
    sor_std_ratio: float = float(cfg.get("sor_std_ratio", 1.5))

    if resolution not in VALID_RESOLUTIONS:
        raise ValueError(f"resolution must be one of {sorted(VALID_RESOLUTIONS)}")
    if not ENDO3R.exists():
        raise FileNotFoundError(
            f"{ENDO3R} not found — run `bash scripts/setup_cluster.sh endo3r` first."
        )
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\nRun `bash scripts/setup_cluster.sh endo3r` to download it."
        )

    typer.echo(f"Input: {input_path}")
    typer.echo(f"Output dir: {output_dir}")
    typer.echo(f"Device: {device} | resolution: {resolution} | kf_every: {_kf_every}")

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = _prepare_frames_dir(input_path, output_dir, frame_stride, max_frames)

    raw_dir = output_dir / "raw"
    result_path = _run_demo(
        frames_dir,
        raw_dir,
        ckpt_path,
        device=device,
        resolution=resolution,
        kf_every=_kf_every,
        offline=offline,
    )

    _postprocess(
        result_path,
        output_dir,
        min_conf_thr=_min_conf_thr,
        outlier_removal=outlier_removal,
        sor_nb_neighbors=sor_nb_neighbors,
        sor_std_ratio=sor_std_ratio,
    )
    typer.echo("Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _run(config_path: str, kf_every: int | None, min_conf_thr: float | None) -> None:
    try:
        run_endo3r_pipeline(config_path, kf_every, min_conf_thr)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Annotated[str, typer.Option("--config", help="Path to YAML config.")] = DEFAULT_CONFIG,
    kf_every: Annotated[int | None, typer.Option("--kf-every", help="Keyframe interval inside demo.py. Overrides YAML.")] = None,
    min_conf_thr: Annotated[float | None, typer.Option("--min-conf-thr", help="Confidence threshold (conf >= 1.0). Overrides YAML.")] = None,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(config, kf_every, min_conf_thr)


@app.command("run")
def run_command(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    kf_every: Annotated[int | None, typer.Option("--kf-every")] = None,
    min_conf_thr: Annotated[float | None, typer.Option("--min-conf-thr")] = None,
) -> None:
    _run(config, kf_every, min_conf_thr)


if __name__ == "__main__":
    app()
