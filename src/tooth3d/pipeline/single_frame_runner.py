"""
Model-agnostic single-frame reconstruction pipeline.

Picks one RGB frame, runs a multi-view depth model on it (DA3, VGGT-Omega, ...),
and unprojects the depth map into a clean 3D surface — no fragile odometry,
no multi-view spike artifacts.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tooth3d.config import load_config
from tooth3d.fusion.single_frame import SingleFrameSettings, reconstruct_single_frame
from tooth3d.io.input_loader import load_frames
from tooth3d.models.registry import MULTIVIEW_CAPABLE_MODELS, build_depth_model


def _pick_frame(frame_paths: list[Path], frame_index: int | None) -> Path:
    if frame_index is None:
        return frame_paths[len(frame_paths) // 2]
    if frame_index < 0 or frame_index >= len(frame_paths):
        raise ValueError(
            f"frame_index={frame_index} out of range (have {len(frame_paths)} frames)"
        )
    return frame_paths[frame_index]


def _depth_stats(depth: np.ndarray) -> dict[str, float]:
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan"), "median": float("nan")}
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
    }


def _save_depth_preview(depth: np.ndarray, out_path: Path) -> None:
    d = depth.astype(np.float32)
    d = d - d.min()
    denom = d.max()
    if denom > 1e-8:
        d /= denom
    vis = cv2.applyColorMap((d * 255.0).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def run_single_frame_pipeline(
    config_path: str,
    *,
    frame_index: int | None = None,
    depth_scale: float = 0.0,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
    downsample_factor: int = 1,
    mesh_method: str = "grid",
    poisson_depth: int = 8,
    grid_edge_threshold_m: float | None = None,
    invert_depth: bool = False,
    log=print,
) -> tuple[Path, Path]:
    """
    Run the single-frame reconstruction pipeline.

    Auto-tuning behaviour:
      - ``depth_scale <= 0`` -> pick a scale that maps the (post-invert)
        median depth to ~0.05 m (intraoral close-up).
      - ``min_depth_m is None`` -> use 0.0 (keep everything closer than max).
      - ``max_depth_m is None`` -> 1.5 x scaled max depth (clip far outliers).
      - ``grid_edge_threshold_m is None`` -> 5% of scaled median (~mm scale).

    Returns the (mesh_path, point_cloud_path) of the reconstructed surface.
    """
    cfg = load_config(config_path)
    if cfg.model.name not in MULTIVIEW_CAPABLE_MODELS:
        raise ValueError(
            f"Model '{cfg.model.name}' is not registered as multi-view capable. "
            f"Expected one of: {sorted(MULTIVIEW_CAPABLE_MODELS)}."
        )

    work_dir = Path(cfg.pipeline.work_dir) / "single_frame"
    frame_dir = work_dir / "frames"
    recon_dir = work_dir / "reconstruction"
    depth_vis_dir = work_dir / "depth_vis"
    for directory in (frame_dir, recon_dir, depth_vis_dir):
        directory.mkdir(parents=True, exist_ok=True)

    log(f"1) Loading frames from: {cfg.pipeline.input_path}")
    frame_paths = load_frames(
        input_path=cfg.pipeline.input_path,
        output_dir=frame_dir,
        frame_stride=cfg.pipeline.frame_stride,
        max_frames=cfg.pipeline.max_frames,
    )
    if not frame_paths:
        raise ValueError("No frames found. Check pipeline.input_path.")
    chosen = _pick_frame(frame_paths, frame_index)
    log(f"   Chose frame: {chosen.name} (out of {len(frame_paths)})")

    bgr = cv2.imread(str(chosen))
    if bgr is None:
        raise ValueError(f"Failed to read frame: {chosen}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    log(f"2) Building model '{cfg.model.name}' (checkpoint={cfg.model.checkpoint}) and running inference...")
    model = build_depth_model(cfg.model)
    if not hasattr(model, "predict_multiview"):
        raise ValueError(
            f"Model '{cfg.model.name}' does not implement predict_multiview()."
        )
    prediction = model.predict_multiview([rgb])

    depth = np.asarray(prediction.depth)[0].astype(np.float32)
    stats = _depth_stats(depth)
    log(
        f"   Depth stats (raw): min={stats['min']:.4f}, max={stats['max']:.4f}, "
        f"mean={stats['mean']:.4f}, median={stats['median']:.4f}"
    )

    intrinsic_matrix: np.ndarray | None = None
    if prediction.intrinsics is not None and prediction.intrinsics.shape[0] > 0:
        intrinsic_matrix = prediction.intrinsics[0]
        log(f"   Got intrinsics from model: fx={intrinsic_matrix[0,0]:.2f}, fy={intrinsic_matrix[1,1]:.2f}")
    else:
        log("   No intrinsics from model, falling back to FOV-derived intrinsics.")

    if prediction.processed_images is not None and prediction.processed_images.shape[0] > 0:
        rgb_used = np.asarray(prediction.processed_images[0]).astype(np.uint8)
    else:
        rgb_used = rgb

    if rgb_used.shape[:2] != depth.shape:
        log(f"   Resizing rgb {rgb_used.shape[:2]} -> depth shape {depth.shape} for unprojection")
        rgb_used = cv2.resize(rgb_used, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)

    _save_depth_preview(depth, depth_vis_dir / f"{chosen.stem}.png")
    log(f"3) Saved depth preview to {depth_vis_dir}")

    log(
        f"4) Reconstructing 3D surface from single frame "
        f"(mesh_method={mesh_method}, invert_depth={invert_depth})..."
    )

    # Compute stats on the depth values AS THE RECONSTRUCTOR WILL SEE THEM
    # (post-invert, pre-scale) so auto thresholds match real behaviour.
    if invert_depth:
        depth_post_invert = 1.0 / np.clip(depth, 1e-6, None)
    else:
        depth_post_invert = depth
    finite = depth_post_invert[np.isfinite(depth_post_invert)]
    if finite.size == 0:
        raise ValueError("Depth map contains no finite values; cannot reconstruct.")
    inverted_median = float(np.median(finite))

    effective_depth_scale = depth_scale
    if depth_scale <= 0:
        effective_depth_scale = (0.05 / inverted_median) if inverted_median > 1e-8 else 1.0
        log(f"   Auto depth_scale = {effective_depth_scale:.5f} (target median 0.05 m)")
    else:
        log(f"   depth_scale = {effective_depth_scale:.5f}")

    scaled_finite = finite * effective_depth_scale
    scaled_median = float(np.median(scaled_finite))
    scaled_max = float(scaled_finite.max())

    effective_min = min_depth_m if min_depth_m is not None else 0.0
    effective_max = (
        max_depth_m
        if max_depth_m is not None
        else max(2.0 * scaled_median, 1.5 * scaled_max)
    )
    effective_edge = (
        grid_edge_threshold_m
        if grid_edge_threshold_m is not None
        else max(0.0015, 0.05 * scaled_median)
    )
    log(
        f"   depth filter: min={effective_min:.4f} m, max={effective_max:.4f} m, "
        f"grid_edge_threshold_m={effective_edge:.5f} m"
    )

    rec = cfg.pipeline.reconstruction
    settings = SingleFrameSettings(
        fov_deg=rec.fov_deg,
        depth_scale=effective_depth_scale,
        min_depth_m=effective_min,
        max_depth_m=effective_max,
        downsample_factor=downsample_factor,
        mesh_method=mesh_method,
        poisson_depth=poisson_depth,
        grid_edge_threshold_m=effective_edge,
        invert_depth=invert_depth,
    )
    mesh_path, pcd_path = reconstruct_single_frame(
        rgb=rgb_used,
        depth_m=depth,
        intrinsic_matrix=intrinsic_matrix,
        output_dir=recon_dir,
        settings=settings,
    )

    log("Done.")
    log(f"- Mesh: {mesh_path}")
    log(f"- Point Cloud: {pcd_path}")
    log(f"- Depth preview: {depth_vis_dir / (chosen.stem + '.png')}")
    return mesh_path, pcd_path
