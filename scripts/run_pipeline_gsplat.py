"""
End-to-end per-patient 3D Gaussian Splatting CLI.

Picks a SplatScene loader + Gaussian init based on the YAML config:

    input.mode = synthetic_render_dir + init.strategy = random_in_bbox
        -> Stage 1 vanilla baseline (GT poses, random init).

    input.mode = synthetic_render_dir + init.strategy = vggt_unproject
        -> Stage 2 A/B (GT or VGGT poses + VGGT-derived init).

    input.mode = video               + init.strategy = vggt_unproject
        -> Stage 3 real video (VGGT poses + VGGT init).

Run via:

    python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vanilla.yaml
    python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.splatting.config import GsplatConfig, load_gsplat_config
from tooth3d.splatting.dataset import (
    SplatScene,
    from_synthetic_render_dir,
    from_vggt_prediction,
    from_video_or_folder,
    load_rgbs,
)
from tooth3d.splatting.init import (
    GaussianInitParams,
    init_from_points,
    random_in_bbox_points,
    sphere_points,
    vggt_unproject_points,
)


app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = "configs/gsplat_vggt_init.yaml"


def _run_vggt(cfg: GsplatConfig, log) -> tuple:
    """Run VGGT-Omega on the frames pointed to by ``cfg.input``.

    Returns ``(prediction, rgbs_passed_in)`` for downstream init / scene.
    """
    from tooth3d.config import ModelConfig
    from tooth3d.models.registry import build_depth_model

    work_dir = Path(cfg.output.work_dir) / "vggt_frames"
    frame_paths = from_video_or_folder(
        cfg.input.path,
        work_dir=work_dir,
        frame_stride=cfg.input.frame_stride,
        max_frames=cfg.input.max_frames,
    )
    log(f"[vggt] decoded {len(frame_paths)} frames -> {work_dir}")
    if not frame_paths:
        raise ValueError(f"No frames decoded from {cfg.input.path}")

    max_views = max(1, int(cfg.vggt.max_views))
    if len(frame_paths) > max_views:
        step = max(1, len(frame_paths) // max_views)
        frame_paths = frame_paths[::step][:max_views]
        log(f"[vggt] subsampled to {len(frame_paths)} views for inference")
    rgbs = load_rgbs(frame_paths)

    model_cfg = ModelConfig(
        name="vggt_omega",
        checkpoint=cfg.vggt.checkpoint,
        device=cfg.vggt.device,
        image_resolution=cfg.vggt.image_resolution,
        enable_alignment=cfg.vggt.enable_alignment,
        load_mode=cfg.vggt.load_mode,
    )
    log(f"[vggt] loading {model_cfg.checkpoint} on device={model_cfg.device}")
    model = build_depth_model(model_cfg)
    prediction = model.predict_multiview(rgbs)
    log(
        f"[vggt] depth shape={prediction.depth.shape} "
        f"extrinsics={None if prediction.extrinsics is None else prediction.extrinsics.shape}"
    )
    return prediction, rgbs


def _build_scene(cfg: GsplatConfig, log) -> tuple[SplatScene, object | None, list | None]:
    """Build a :class:`SplatScene` per the YAML config.

    Returns ``(scene, vggt_prediction, vggt_source_rgbs)`` — the last two
    are ``None`` when VGGT didn't run, otherwise reused by the init step
    to avoid running VGGT twice.
    """
    mode = cfg.input.mode.lower()
    pose_source = cfg.input.pose_source.lower()

    if mode == "synthetic_render_dir":
        gt_scene = from_synthetic_render_dir(
            cfg.input.path,
            patient_id=cfg.input.patient_id,
            jaw=cfg.input.jaw,
            max_views=cfg.input.max_views,
        )
        log(
            f"[scene] synthetic_render_dir: {gt_scene.num_views} views "
            f"({gt_scene.metadata.get('patient_id')}, {gt_scene.metadata.get('jaw')})"
        )

        if pose_source == "gt":
            return gt_scene, None, None

        if pose_source == "vggt":
            # Use GT RGBs but VGGT poses. We run VGGT on the GT renders.
            prediction, vggt_rgbs = _run_vggt_on_rgbs(cfg, gt_scene, log)
            vggt_scene = from_vggt_prediction(prediction, source_rgbs=vggt_rgbs)
            vggt_scene.metadata.update(gt_scene.metadata)
            return vggt_scene, prediction, vggt_rgbs

        raise ValueError(f"Unknown pose_source {pose_source!r}")

    if mode in {"video", "image_folder"}:
        if pose_source != "vggt":
            raise ValueError(
                f"pose_source={pose_source!r} requires mode=synthetic_render_dir; "
                "real videos / image folders have no GT poses."
            )
        prediction, vggt_rgbs = _run_vggt(cfg, log)
        scene = from_vggt_prediction(prediction, source_rgbs=vggt_rgbs)
        return scene, prediction, vggt_rgbs

    raise ValueError(f"Unknown input.mode {cfg.input.mode!r}")


def _run_vggt_on_rgbs(cfg: GsplatConfig, gt_scene: SplatScene, log):
    """Run VGGT-Omega on the RGBs already loaded in ``gt_scene``.

    Used in Stage 2's "VGGT poses + GT RGBs" branch so we don't re-decode
    anything from disk.
    """
    from tooth3d.config import ModelConfig
    from tooth3d.models.registry import build_depth_model

    rgbs = [gt_scene.rgbs[i] for i in range(gt_scene.num_views)]
    model_cfg = ModelConfig(
        name="vggt_omega",
        checkpoint=cfg.vggt.checkpoint,
        device=cfg.vggt.device,
        image_resolution=cfg.vggt.image_resolution,
        enable_alignment=cfg.vggt.enable_alignment,
        load_mode=cfg.vggt.load_mode,
    )
    log(f"[vggt] loading {model_cfg.checkpoint} on device={model_cfg.device}")
    model = build_depth_model(model_cfg)
    prediction = model.predict_multiview(rgbs)
    return prediction, rgbs


def _build_init(
    cfg: GsplatConfig,
    scene: SplatScene,
    vggt_prediction,
    vggt_rgbs,
    log,
) -> GaussianInitParams:
    strategy = cfg.init.strategy.lower()
    log(f"[init] strategy={strategy}")

    if strategy == "random_in_bbox":
        bbox_min, bbox_max = _camera_bbox(scene)
        xyz, rgb = random_in_bbox_points(
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            num_points=cfg.init.num_points,
            seed=cfg.trainer.random_seed,
        )

    elif strategy == "sphere":
        center, half = _camera_bbox_center_half(scene)
        radius = float(cfg.init.sphere_radius_factor * np.linalg.norm(half))
        xyz, rgb = sphere_points(
            center=center,
            radius=radius,
            num_points=cfg.init.num_points,
            seed=cfg.trainer.random_seed,
        )

    elif strategy == "vggt_unproject":
        if vggt_prediction is None:
            # Stage 2 with pose_source=gt still needs VGGT for the init point cloud.
            prediction, vggt_rgbs = _run_vggt_on_rgbs(cfg, scene, log)
        else:
            prediction = vggt_prediction
        xyz, rgb = vggt_unproject_points(
            prediction,
            rgbs=vggt_rgbs if vggt_rgbs is not None else [scene.rgbs[i] for i in range(scene.num_views)],
            conf_quantile=cfg.init.conf_quantile,
            voxel_downsample_size=cfg.init.voxel_downsample_size,
            max_points=cfg.init.max_points,
            seed=cfg.trainer.random_seed,
        )
    else:
        raise ValueError(f"Unknown init.strategy {strategy!r}")

    log(f"[init] {xyz.shape[0]} initial points")
    return init_from_points(
        xyz=xyz,
        rgb=rgb,
        sh_degree=cfg.trainer.sh_degree,
        init_scale_k=cfg.init.init_scale_k,
        init_opacity=cfg.init.init_opacity,
    )


def _camera_bbox(scene: SplatScene) -> tuple[np.ndarray, np.ndarray]:
    R = scene.extrinsics[:, :3, :3]
    t = scene.extrinsics[:, :3, 3]
    origins = np.einsum("nij,nj->ni", np.transpose(R, (0, 2, 1)), -t)
    center = origins.mean(axis=0)
    half_extent = np.maximum((origins.max(axis=0) - origins.min(axis=0)) * 0.5, 1e-3)
    # Inflate so the init cloud actually surrounds the visible volume.
    bbox_min = center - half_extent * 1.5
    bbox_max = center + half_extent * 1.5
    return bbox_min.astype(np.float32), bbox_max.astype(np.float32)


def _camera_bbox_center_half(scene: SplatScene) -> tuple[np.ndarray, np.ndarray]:
    bbox_min, bbox_max = _camera_bbox(scene)
    center = 0.5 * (bbox_min + bbox_max)
    half = 0.5 * (bbox_max - bbox_min)
    return center.astype(np.float32), half.astype(np.float32)


@app.command("run")
def run(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
) -> None:
    """Fit a per-patient 3DGS scene end-to-end."""
    cfg = load_gsplat_config(config)
    work_dir = Path(cfg.output.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    typer.echo(f"[cfg] loaded {config} -> work_dir={work_dir}")

    scene, vggt_prediction, vggt_rgbs = _build_scene(cfg, typer.echo)
    init_params = _build_init(cfg, scene, vggt_prediction, vggt_rgbs, typer.echo)

    from tooth3d.splatting.trainer import train_gsplat

    ply_path = train_gsplat(scene, init_params, cfg, log=typer.echo)
    typer.echo(f"[done] gaussians.ply -> {ply_path}")


@app.command("preview-init")
def preview_init(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    output_ply: Annotated[str, typer.Option("--output-ply")] = "",
) -> None:
    """Build init params and dump them as a .ply WITHOUT running training.

    Handy for inspecting the VGGT-init point cloud on a Mac before
    shipping the job to a CUDA box.
    """
    cfg = load_gsplat_config(config)
    scene, vggt_prediction, vggt_rgbs = _build_scene(cfg, typer.echo)
    init_params = _build_init(cfg, scene, vggt_prediction, vggt_rgbs, typer.echo)

    from tooth3d.splatting.ply_io import write_gaussians_ply

    out_path = Path(output_ply) if output_ply else Path(cfg.output.work_dir) / "init_gaussians.ply"
    write_gaussians_ply(
        out_path,
        means=init_params.means,
        quats=init_params.quats,
        log_scales=init_params.log_scales,
        opacities=init_params.opacities,
        sh_dc=init_params.sh_dc,
        sh_rest=init_params.sh_rest,
    )
    typer.echo(f"[preview-init] {init_params.num_points} gaussians -> {out_path}")


if __name__ == "__main__":
    app()
