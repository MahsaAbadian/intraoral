"""
Dense SLAM CLI wrapping MASt3R-SLAM (CVPR 2025).

MASt3R-SLAM wraps the MASt3R two-view prior in a real-time SLAM loop:
frame tracking, keyframing, retrieval-based loop closure, and second-order
global pose-graph optimisation. Unlike vanilla MASt3R it stays globally
consistent on long sequences, and unlike SLAM3R it outputs camera poses.

This script launches the vendored MASt3R-SLAM headless (``--no-viz``) on a
video or image folder, then collects its outputs into our standard layout
(coloured PLY + camera_poses.json).

Usage
-----
    source .venv/bin/activate
    python scripts/run_mast3r_slam.py run --config configs/mast3r_slam_mouth.yaml

Outputs
-------
    outputs/mast3r_slam_mouth/
        teeth_points.ply        keyframe point cloud (world frame)
        trajectory_tum.txt      keyframe trajectory (TUM format, raw)
        camera_poses.json       per-keyframe cam-to-world 4x4
        keyframes/              keyframe RGB images
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
import yaml

ROOT = Path(__file__).resolve().parents[1]
MAST3R_SLAM = ROOT / "third_party" / "mast3r-slam"

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = str(ROOT / "configs" / "mast3r_slam_mouth.yaml")


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Unit quaternion (x, y, z, w) → 3x3 rotation matrix."""
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _tum_traj_to_json(traj_file: Path, out_file: Path) -> int:
    """Convert a TUM trajectory (t x y z qx qy qz qw, cam-to-world) to our JSON."""
    poses = []
    for line in traj_file.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 8:
            continue
        t, x, y, z, qx, qy, qz, qw = (float(v) for v in parts)
        c2w = np.eye(4)
        c2w[:3, :3] = _quat_to_rotmat(qx, qy, qz, qw)
        c2w[:3, 3] = [x, y, z]
        poses.append({"timestamp": t, "cam2world": c2w.tolist()})
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(poses, f, indent=2)
    return len(poses)


# ── core pipeline ─────────────────────────────────────────────────────────────

def run_mast3r_slam_pipeline(config_path: str, no_calib: bool) -> None:
    cfg = _load_config(config_path)

    input_path = ROOT / cfg["input_path"]
    output_dir = ROOT / cfg["output_dir"]
    calib = str(cfg.get("calib") or "")

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if not (MAST3R_SLAM / "main.py").exists():
        raise FileNotFoundError(
            f"MASt3R-SLAM not found at {MAST3R_SLAM} — run `bash scripts/setup_cluster.sh mast3r-slam`"
        )
    ckpt = MAST3R_SLAM / "checkpoints" / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint missing: {ckpt}\nRun `bash scripts/setup_cluster.sh mast3r-slam` to download it."
        )

    save_as = output_dir.name
    seq_name = input_path.stem  # MASt3R-SLAM names outputs after the dataset stem

    cmd = [
        sys.executable, "main.py",
        "--dataset", str(input_path),
        "--config", str(Path(config_path).resolve()),
        "--save-as", save_as,
        "--no-viz",
    ]
    if calib and not no_calib:
        calib_path = ROOT / calib
        if not calib_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {calib_path}")
        cmd += ["--calib", str(calib_path)]
        typer.echo(f"Calibration: {calib_path}")
    else:
        typer.echo("Calibration: none (uncalibrated generic central camera)")

    typer.echo(f"Input: {input_path}")
    typer.echo(f"Output dir: {output_dir}")
    typer.echo(f"Running MASt3R-SLAM headless (cwd={MAST3R_SLAM}) …")
    typer.echo("  " + " ".join(cmd))

    # main.py writes to logs/<save_as>/ relative to its own repo root.
    subprocess.run(cmd, cwd=MAST3R_SLAM, check=True)

    # ── collect outputs into our standard layout ──────────────────────────────
    log_dir = MAST3R_SLAM / "logs" / save_as
    traj_src = log_dir / f"{seq_name}.txt"
    ply_src = log_dir / f"{seq_name}.ply"
    kf_src = log_dir / "keyframes" / seq_name

    output_dir.mkdir(parents=True, exist_ok=True)

    if not ply_src.exists() or not traj_src.exists():
        raise FileNotFoundError(
            f"Expected outputs missing under {log_dir} — SLAM likely failed before "
            "completing (check the console output above)."
        )

    shutil.copy2(ply_src, output_dir / "teeth_points.ply")
    typer.echo(f"Saved point cloud → {output_dir / 'teeth_points.ply'}")

    shutil.copy2(traj_src, output_dir / "trajectory_tum.txt")
    n = _tum_traj_to_json(traj_src, output_dir / "camera_poses.json")
    typer.echo(f"Saved {n} keyframe poses → {output_dir / 'camera_poses.json'}")

    if kf_src.exists():
        kf_dst = output_dir / "keyframes"
        if kf_dst.exists():
            shutil.rmtree(kf_dst)
        shutil.copytree(kf_src, kf_dst)
        typer.echo(f"Saved keyframe images → {kf_dst}")

    typer.echo("Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _run(config_path: str, no_calib: bool) -> None:
    try:
        run_mast3r_slam_pipeline(config_path, no_calib)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Annotated[str, typer.Option("--config", help="Path to YAML config.")] = DEFAULT_CONFIG,
    no_calib: Annotated[bool, typer.Option("--no-calib", help="Ignore the calib entry in the YAML.")] = False,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(config, no_calib)


@app.command("run")
def run_command(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    no_calib: Annotated[bool, typer.Option("--no-calib")] = False,
) -> None:
    _run(config, no_calib)


if __name__ == "__main__":
    app()
