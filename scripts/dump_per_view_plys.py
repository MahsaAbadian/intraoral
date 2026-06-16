"""
Dump per-view point clouds (.ply) from a multi-view depth model.

This is a *standalone* helper for evaluating external point-cloud registration
tools (e.g. RAP - https://github.com/PRBonn/RAP) against the same data your
DA3 / VGGT-Omega pipeline already consumes. It deliberately does **not** touch
the existing pipeline code: it just reuses the config + model loaders, runs
inference once, unprojects each view into its own point cloud, and writes a
folder of .ply files (+ the model's predicted poses for ground-truth
comparison).

Typical usage (intraoral / VGGT-Omega):

    python scripts/dump_per_view_plys.py \\
        --config configs/vggt_omega.yaml \\
        --output-dir outputs/per_view_plys/vggt_omega \\
        --frame camera

You then feed the resulting `view_*.ply` files into RAP's `app.py` / `demo.py`
from a separate conda env. `frame=camera` is what RAP expects (each cloud in
its own camera frame, registration recovers the pose). `frame=world` applies
the model's predicted extrinsics, which is useful for *visualising* how
disjoint the per-view clouds look before any external registration runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import open3d as o3d
import typer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.config import load_config
from tooth3d.io.input_loader import load_frames
from tooth3d.models.registry import MULTIVIEW_CAPABLE_MODELS, build_depth_model


app = typer.Typer(add_completion=False, no_args_is_help=True)


def _intrinsics_from_fov(w: int, h: int, fov_deg: float) -> tuple[float, float, float, float]:
    fx = 0.5 * w / np.tan(np.deg2rad(fov_deg) / 2.0)
    return fx, fx, w / 2.0, h / 2.0


def _unproject_view(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray | None,
    conf: np.ndarray | None,
    *,
    conf_quantile: float,
    max_depth_quantile: float,
    fov_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject a single view's depth map into camera-space (N, 3) points + (N, 3) RGB colors."""
    d = depth.astype(np.float32)
    h, w = d.shape

    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

    if K is not None:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    else:
        fx, fy, cx, cy = _intrinsics_from_fov(w, h, fov_deg)

    finite = d[np.isfinite(d)]
    if finite.size == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    max_depth = float(np.quantile(finite, max_depth_quantile)) * 1.05
    mask = np.isfinite(d) & (d > 0) & (d < max_depth)

    if conf is not None and conf_quantile > 0 and conf.shape == d.shape:
        finite_c = conf[np.isfinite(conf)]
        if finite_c.size > 0:
            thr = float(np.quantile(finite_c, conf_quantile))
            mask = mask & (conf >= thr)

    if not np.any(mask):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    u = uu[mask].astype(np.float32)
    v = vv[mask].astype(np.float32)
    z = d[mask].astype(np.float32)

    x_cam = (u - cx) * z / fx
    y_cam = (v - cy) * z / fy
    P_cam = np.stack([x_cam, y_cam, z], axis=-1)
    colors = rgb[mask].astype(np.float32) / 255.0
    return P_cam, colors


def _to_world(P_cam: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Apply a world-to-camera extrinsic (OpenCV/COLMAP) to bring camera-space points into world."""
    R = E[:3, :3].astype(np.float32)
    t = E[:3, 3].astype(np.float32)
    return (P_cam - t[None, :]) @ R


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    o3d.io.write_point_cloud(str(path), pcd)


def _standardize_extrinsics(extrinsics: np.ndarray | None) -> np.ndarray:
    """Return extrinsics as a (N, 4, 4) array so downstream tools have a stable shape."""
    if extrinsics is None:
        return np.zeros((0, 4, 4), dtype=np.float32)
    E = np.asarray(extrinsics).astype(np.float32)
    if E.ndim != 3:
        raise ValueError(f"extrinsics must be 3-D (got shape {E.shape}).")
    if E.shape[-2:] == (4, 4):
        return E
    if E.shape[-2:] == (3, 4):
        bot = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=E.dtype), (E.shape[0], 1, 1))
        return np.concatenate([E, bot], axis=1)
    raise ValueError(f"Unexpected extrinsics shape {E.shape}; expected (N, 3, 4) or (N, 4, 4).")


def _run(
    config: str,
    output_dir: str,
    max_views: int,
    frame: str,
    conf_quantile: float,
    max_depth_quantile: float,
    max_points_per_view: int,
    seed: int,
) -> None:
    if frame not in ("camera", "world"):
        raise typer.BadParameter("--frame must be 'camera' or 'world'.")

    cfg = load_config(config)
    if cfg.model.name not in MULTIVIEW_CAPABLE_MODELS:
        raise typer.BadParameter(
            f"Model '{cfg.model.name}' is not registered as multi-view capable. "
            f"Expected one of: {sorted(MULTIVIEW_CAPABLE_MODELS)}."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(f"1) Loading frames from: {cfg.pipeline.input_path}")
    frame_paths = load_frames(
        input_path=cfg.pipeline.input_path,
        output_dir=Path(cfg.pipeline.work_dir) / "frames",
        frame_stride=cfg.pipeline.frame_stride,
        max_frames=cfg.pipeline.max_frames,
    )
    if not frame_paths:
        raise typer.BadParameter("No frames found. Check pipeline.input_path.")

    if len(frame_paths) > max_views:
        step = max(1, len(frame_paths) // max_views)
        frame_paths = frame_paths[::step][:max_views]
    typer.echo(f"   Using {len(frame_paths)} views")

    rgbs: list[np.ndarray] = []
    for fp in frame_paths:
        bgr = cv2.imread(str(fp))
        if bgr is None:
            continue
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not rgbs:
        raise typer.BadParameter("Failed to load any frames.")

    typer.echo(
        f"2) Building model '{cfg.model.name}' (checkpoint={cfg.model.checkpoint}) "
        f"and running multi-view inference on {len(rgbs)} views..."
    )
    model = build_depth_model(cfg.model)
    if not hasattr(model, "predict_multiview"):
        raise typer.BadParameter(
            f"Model '{cfg.model.name}' does not implement predict_multiview()."
        )
    prediction = model.predict_multiview(rgbs)

    depths = prediction.depth
    intrinsics = prediction.intrinsics
    extrinsics = prediction.extrinsics
    conf = prediction.conf
    processed = [np.asarray(img).astype(np.uint8) for img in prediction.processed_images]
    if len(processed) != depths.shape[0]:
        processed = rgbs[: depths.shape[0]]

    if frame == "world" and extrinsics is None:
        raise typer.BadParameter(
            "Model did not return extrinsics; '--frame world' is not possible. "
            "Use '--frame camera' (which is what external registration tools expect anyway)."
        )

    typer.echo(f"3) Unprojecting {depths.shape[0]} views into per-view point clouds (frame={frame})...")
    rng = np.random.default_rng(seed)

    meta: dict = {
        "model": cfg.model.name,
        "checkpoint": cfg.model.checkpoint,
        "frame": frame,
        "fov_fallback_deg": cfg.pipeline.reconstruction.fov_deg,
        "conf_quantile": conf_quantile,
        "max_depth_quantile": max_depth_quantile,
        "max_points_per_view": max_points_per_view,
        "source_frames": [str(fp) for fp in frame_paths[: depths.shape[0]]],
        "views": [],
    }

    for i in range(depths.shape[0]):
        K = intrinsics[i] if intrinsics is not None else None
        c = conf[i] if conf is not None and i < conf.shape[0] else None
        P_cam, colors = _unproject_view(
            rgb=processed[i],
            depth=depths[i],
            K=K,
            conf=c,
            conf_quantile=conf_quantile,
            max_depth_quantile=max_depth_quantile,
            fov_deg=cfg.pipeline.reconstruction.fov_deg,
        )

        if frame == "world" and P_cam.shape[0] > 0:
            P_out = _to_world(P_cam, extrinsics[i])
        else:
            P_out = P_cam

        if max_points_per_view > 0 and P_out.shape[0] > max_points_per_view:
            idx = rng.choice(P_out.shape[0], size=max_points_per_view, replace=False)
            P_out = P_out[idx]
            colors = colors[idx]

        ply_path = out_dir / f"view_{i:03d}.ply"
        _write_ply(ply_path, P_out, colors)
        meta["views"].append(
            {"index": i, "ply": ply_path.name, "n_points": int(P_out.shape[0])}
        )
        typer.echo(f"   view {i:03d}: {P_out.shape[0]:>7d} points -> {ply_path.name}")

    poses_path = out_dir / "poses.npz"
    np.savez(
        poses_path,
        extrinsics_4x4=_standardize_extrinsics(extrinsics),
        intrinsics=(
            np.asarray(intrinsics).astype(np.float32)
            if intrinsics is not None
            else np.zeros((0, 3, 3), dtype=np.float32)
        ),
    )

    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    typer.echo("")
    typer.echo("Done.")
    typer.echo(f"- Per-view PLYs:           {out_dir}/view_*.ply  ({depths.shape[0]} files)")
    typer.echo(f"- Predicted poses (model): {poses_path}")
    typer.echo(f"- Metadata:                {meta_path}")
    typer.echo("")
    typer.echo("Next steps (from a separate RAP conda env):")
    typer.echo("  conda activate py310-rap")
    typer.echo(f"  cd /path/to/RAP && python app.py    # upload {out_dir}/view_*.ply")
    typer.echo("  # or use RAP's batch demo: python demo.py  (see RAP README)")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Annotated[str, typer.Option("--config", help="Pipeline config (vggt_omega or depth_anything_v3).")] = "configs/vggt_omega.yaml",
    output_dir: Annotated[str, typer.Option("--output-dir", help="Where to write per-view .ply files.")] = "outputs/per_view_plys",
    max_views: Annotated[int, typer.Option("--max-views", help="Cap on number of views fed to the model.")] = 24,
    frame: Annotated[str, typer.Option("--frame", help="'camera' (per-view camera frame; what RAP expects) or 'world' (apply model poses).")] = "camera",
    conf_quantile: Annotated[float, typer.Option("--conf-quantile", help="Drop points below this per-view confidence quantile. 0 disables.")] = 0.5,
    max_depth_quantile: Annotated[float, typer.Option("--max-depth-quantile", help="Per-view depth quantile clip (rejects far/outlier points).")] = 0.98,
    max_points_per_view: Annotated[int, typer.Option("--max-points-per-view", help="Random subsample each view to at most this many points. 0 disables.")] = 50000,
    seed: Annotated[int, typer.Option("--seed", help="RNG seed for the per-view subsample.")] = 0,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(config, output_dir, max_views, frame, conf_quantile, max_depth_quantile, max_points_per_view, seed)


@app.command("run")
def run_command(
    config: Annotated[str, typer.Option("--config")] = "configs/vggt_omega.yaml",
    output_dir: Annotated[str, typer.Option("--output-dir")] = "outputs/per_view_plys",
    max_views: Annotated[int, typer.Option("--max-views")] = 24,
    frame: Annotated[str, typer.Option("--frame")] = "camera",
    conf_quantile: Annotated[float, typer.Option("--conf-quantile")] = 0.5,
    max_depth_quantile: Annotated[float, typer.Option("--max-depth-quantile")] = 0.98,
    max_points_per_view: Annotated[int, typer.Option("--max-points-per-view")] = 50000,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    _run(config, output_dir, max_views, frame, conf_quantile, max_depth_quantile, max_points_per_view, seed)


if __name__ == "__main__":
    app()
