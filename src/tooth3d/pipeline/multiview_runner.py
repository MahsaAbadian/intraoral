"""
Model-agnostic multi-view reconstruction pipeline.

Any depth model in the registry that exposes `predict_multiview(rgbs)` and
returns a :class:`MultiViewPrediction` (DA3, VGGT-Omega, ...) plugs into this
runner.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tooth3d.config import load_config
from tooth3d.fusion.tsdf import TSDFFusionSettings, fuse_tsdf
from tooth3d.fusion.unproject import UnprojectFusionSettings, unproject_multiview
from tooth3d.io.input_loader import load_frames
from tooth3d.models.registry import MULTIVIEW_CAPABLE_MODELS, build_depth_model


def _save_depth_previews(depths_m: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(depths_m.shape[0]):
        d = depths_m[i].astype(np.float32)
        d = d - d.min()
        denom = d.max()
        if denom > 1e-8:
            d /= denom
        vis = cv2.applyColorMap((d * 255.0).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(out_dir / f"frame_{i:05d}.png"), vis)


def run_multiview_pipeline(
    config_path: str,
    *,
    max_views: int = 24,
    depth_scale: float = 0.0,
    depth_trunc_m: float | None = None,
    voxel_length: float | None = None,
    sdf_trunc: float | None = None,
    invert_depth: bool | None = None,
    log=print,
) -> tuple[Path, Path]:
    """
    Run the full multi-view depth + TSDF fusion pipeline.

    ``invert_depth=None`` (default) reads the value from the YAML
    ``reconstruction.invert_depth`` field.  Pass ``True``/``False`` explicitly
    to override from the CLI without touching the config.

    Returns the (mesh_path, point_cloud_path) of the reconstructed scene.
    """
    cfg = load_config(config_path)

    if cfg.model.name not in MULTIVIEW_CAPABLE_MODELS:
        raise ValueError(
            f"Model '{cfg.model.name}' is not registered as multi-view capable. "
            f"Expected one of: {sorted(MULTIVIEW_CAPABLE_MODELS)}."
        )

    work_dir = Path(cfg.pipeline.work_dir)
    frame_dir = work_dir / "frames"
    depth_vis_dir = work_dir / "depth_vis"
    recon_dir = work_dir / "reconstruction"
    for directory in (frame_dir, depth_vis_dir, recon_dir):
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
    log(f"   Loaded {len(frame_paths)} frames")

    if len(frame_paths) > max_views:
        step = max(1, len(frame_paths) // max_views)
        frame_paths = frame_paths[::step][:max_views]
        log(f"   Subsampled to {len(frame_paths)} views for multi-view inference")

    log("2) Loading frames into memory...")
    rgbs: list[np.ndarray] = []
    for fp in frame_paths:
        bgr = cv2.imread(str(fp))
        if bgr is None:
            continue
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not rgbs:
        raise ValueError("Could not load any frames.")

    log(
        f"3) Building model '{cfg.model.name}' (checkpoint={cfg.model.checkpoint}) "
        f"and running inference on {len(rgbs)} views..."
    )
    model = build_depth_model(cfg.model)
    if not hasattr(model, "predict_multiview"):
        raise ValueError(
            f"Model '{cfg.model.name}' does not implement predict_multiview()."
        )
    prediction = model.predict_multiview(rgbs)

    depths_m = prediction.depth
    finite = depths_m[np.isfinite(depths_m)]
    if finite.size > 0:
        log(
            f"   Depth stats: min={float(finite.min()):.4f}, max={float(finite.max()):.4f}, "
            f"mean={float(finite.mean()):.4f}, median={float(np.median(finite)):.4f}"
        )
    log(f"   Got depth shape: {depths_m.shape}")
    if prediction.intrinsics is not None:
        log(f"   Got intrinsics: {prediction.intrinsics.shape}")
    else:
        log("   WARNING: model did not return intrinsics; falling back to FOV-derived intrinsics.")
    if prediction.extrinsics is None:
        raise ValueError(
            "Multi-view model did not return camera poses (extrinsics). "
            "Multi-view fusion is not meaningful without poses.\n"
            "Possible fixes:\n"
            "  1) Pick a multi-view checkpoint that estimates poses, e.g.\n"
            "     - depth-anything/DA3-LARGE-1.1\n"
            "     - facebook/VGGT-Omega (any 1B checkpoint)\n"
            "  2) Or use the single-frame pipeline (recommended for near-static videos):\n"
            "     scripts/run_single_frame_da3.py or run_single_frame_vggt_omega.py"
        )
    log(f"   Got extrinsics (camera poses): {prediction.extrinsics.shape}")

    log("4) Saving depth previews...")
    _save_depth_previews(depths_m, depth_vis_dir)

    rec = cfg.pipeline.reconstruction
    fusion_method = (rec.fusion_method or "tsdf").lower()
    # CLI flag takes precedence; fall back to YAML value.
    if invert_depth is None:
        invert_depth = rec.invert_depth
    log(f"   invert_depth = {invert_depth} (from {'CLI' if invert_depth != rec.invert_depth else 'YAML'})")

    rgbs_used = [np.asarray(img).astype(np.uint8) for img in prediction.processed_images]
    if len(rgbs_used) != depths_m.shape[0]:
        rgbs_used = rgbs[: depths_m.shape[0]]

    if fusion_method == "unproject":
        log("5) Unprojecting multi-view depth into a fused point cloud (HF-demo-style)...")
        mesh_path, pcd_path = _run_unproject(
            prediction_depth=depths_m,
            prediction_intrinsics=prediction.intrinsics,
            prediction_extrinsics=prediction.extrinsics,
            prediction_conf=prediction.conf,
            rgbs_used=rgbs_used,
            rec=rec,
            output_dir=recon_dir,
            log=log,
        )
    elif fusion_method == "tsdf":
        log("5) Fusing TSDF volume from multi-view outputs...")
        mesh_path, pcd_path = _run_tsdf(
            depths_m=depths_m,
            prediction_intrinsics=prediction.intrinsics,
            prediction_extrinsics=prediction.extrinsics,
            prediction_conf=prediction.conf,
            rgbs_used=rgbs_used,
            rec=rec,
            depth_scale=depth_scale,
            depth_trunc_m=depth_trunc_m,
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            invert_depth=invert_depth,
            output_dir=recon_dir,
            log=log,
        )
    else:
        raise ValueError(
            f"Unknown fusion_method '{rec.fusion_method}'. "
            "Use 'tsdf' (TSDF integration; default) or 'unproject' "
            "(point-cloud unprojection; recommended for VGGT-Omega)."
        )

    log("Done.")
    log(f"- Mesh: {mesh_path}")
    log(f"- Point Cloud: {pcd_path}")
    log(f"- Depth previews: {depth_vis_dir}")
    return mesh_path, pcd_path


def _run_tsdf(
    depths_m: np.ndarray,
    prediction_intrinsics: np.ndarray | None,
    prediction_extrinsics: np.ndarray,
    prediction_conf: np.ndarray | None,
    rgbs_used: list[np.ndarray],
    rec,
    depth_scale: float,
    depth_trunc_m: float | None,
    voxel_length: float | None,
    sdf_trunc: float | None,
    invert_depth: bool,
    output_dir: Path,
    log,
) -> tuple[Path, Path]:
    # Compute stats on the depth values AS FUSION WILL SEE THEM
    # (post-invert, pre-scale), so the auto depth_scale brings the
    # post-invert median to ~0.05 m instead of the raw median.
    if invert_depth:
        depth_post_invert = 1.0 / np.clip(depths_m, 1e-6, None)
    else:
        depth_post_invert = depths_m
    finite_post = depth_post_invert[np.isfinite(depth_post_invert)]
    median_post = float(np.median(finite_post)) if finite_post.size > 0 else 1.0

    effective_depth_scale = depth_scale
    if depth_scale <= 0:
        effective_depth_scale = (0.05 / median_post) if median_post > 1e-8 else 1.0
        log(f"   Auto depth_scale = {effective_depth_scale:.5f} (target post-invert median 0.05 m)")
    else:
        log(f"   depth_scale = {effective_depth_scale:.5f}")

    scaled_max = float(finite_post.max()) * effective_depth_scale if finite_post.size > 0 else 1.0
    auto_trunc = max(0.05, 1.5 * scaled_max)
    auto_voxel = max(0.0005, auto_trunc / 200.0)
    auto_sdf = 4.0 * auto_voxel

    effective_trunc = depth_trunc_m if depth_trunc_m is not None else auto_trunc
    effective_voxel = voxel_length if voxel_length is not None else auto_voxel
    effective_sdf = sdf_trunc if sdf_trunc is not None else auto_sdf

    log(
        f"   TSDF settings: depth_trunc_m={effective_trunc:.4f}, "
        f"voxel_length={effective_voxel:.5f}, sdf_trunc={effective_sdf:.5f}"
    )
    log(
        f"   invert_depth = {invert_depth} "
        "(False = treat model output as depth; True = treat as disparity)"
    )

    t = prediction_extrinsics[:, :3, 3]
    t_norms = np.linalg.norm(t, axis=1)
    log(
        f"   Pose translation magnitudes (model units): "
        f"min={float(t_norms.min()):.4f}, max={float(t_norms.max()):.4f}, "
        f"mean={float(t_norms.mean()):.4f}"
    )
    scaled_t_norms = t_norms * effective_depth_scale
    log(
        f"   After depth_scale (real meters): "
        f"min={float(scaled_t_norms.min()):.4f}, max={float(scaled_t_norms.max()):.4f}, "
        f"mean={float(scaled_t_norms.mean()):.4f}"
    )
    if scaled_t_norms.max() > 5.0 * effective_trunc:
        log(
            "   WARNING: scaled camera translations are larger than the TSDF "
            "truncation radius. Fused volumes may not overlap. If the scene "
            "looks like disconnected fragments, switch to fusion_method=unproject."
        )

    settings = TSDFFusionSettings(
        voxel_length=effective_voxel,
        sdf_trunc=effective_sdf,
        depth_trunc_m=effective_trunc,
        fov_deg=rec.fov_deg,
        depth_scale=effective_depth_scale,
        invert_depth=invert_depth,
    )

    return fuse_tsdf(
        rgbs=rgbs_used,
        depths_m=depths_m,
        intrinsics=prediction_intrinsics,
        extrinsics=prediction_extrinsics,
        conf=prediction_conf,
        output_dir=output_dir,
        settings=settings,
    )


def _run_unproject(
    prediction_depth: np.ndarray,
    prediction_intrinsics: np.ndarray | None,
    prediction_extrinsics: np.ndarray,
    prediction_conf: np.ndarray | None,
    rgbs_used: list[np.ndarray],
    rec,
    output_dir: Path,
    log,
) -> tuple[Path, Path]:
    finite = prediction_depth[np.isfinite(prediction_depth)]
    if finite.size > 0:
        log(
            f"   Using model depth as-is (no rescaling): "
            f"median={float(np.median(finite)):.4f}, "
            f"p98={float(np.quantile(finite, 0.98)):.4f}"
        )

    t = prediction_extrinsics[:, :3, 3]
    t_norms = np.linalg.norm(t, axis=1)
    log(
        f"   Pose translation magnitudes (model units, unscaled): "
        f"min={float(t_norms.min()):.4f}, max={float(t_norms.max()):.4f}, "
        f"mean={float(t_norms.mean()):.4f}"
    )
    log(
        f"   Unproject settings: conf_quantile={rec.conf_quantile:.2f}, "
        f"mesh_method={rec.mesh_method}"
    )

    settings = UnprojectFusionSettings(
        min_depth=0.0,
        max_depth=0.0,
        conf_quantile=float(rec.conf_quantile),
        mesh_method=rec.mesh_method,
    )

    return unproject_multiview(
        rgbs=rgbs_used,
        depths_m=prediction_depth,
        intrinsics=prediction_intrinsics,
        extrinsics=prediction_extrinsics,
        conf=prediction_conf,
        output_dir=output_dir,
        settings=settings,
        fov_deg=rec.fov_deg,
    )
