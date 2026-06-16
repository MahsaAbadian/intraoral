"""
Config dataclasses + YAML loader for the 3DGS pipeline.

A single ``GsplatConfig`` covers the three Stage 1-3 scenarios laid out
in the plan:

  Stage 1 (vanilla baseline):
      input.mode = "synthetic_render_dir"
      input.pose_source = "gt"
      init.strategy = "random_in_bbox"

  Stage 2 (VGGT-initialized on rendered frames):
      input.mode = "synthetic_render_dir"
      input.pose_source = "vggt"        # or "gt" for an init-only A/B
      init.strategy = "vggt_unproject"

  Stage 3 (VGGT-initialized on real video):
      input.mode = "video"
      input.pose_source = "vggt"
      init.strategy = "vggt_unproject"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class VGGTConfig:
    """Settings forwarded to ``VGGTOmegaModel`` when poses/init come from VGGT."""

    checkpoint: str = "checkpoints/vggt_omega_1b_512.pt"
    device: str = "auto"
    image_resolution: int = 512
    enable_alignment: bool = False
    load_mode: str = "balanced"
    max_views: int = 24


@dataclass
class InputConfig:
    """Where frames + (optionally) ground-truth poses come from."""

    # "synthetic_render_dir" | "video" | "image_folder"
    mode: str = "synthetic_render_dir"
    # For synthetic_render_dir: a folder of {patient}_{jaw}_{view}.npz files
    # (output of tools/render_synthetic_dataset.py). For video / image_folder:
    # the path to the video file or a folder of images.
    path: str = "data/gsplat_eval/sample_patient"
    # Only used when mode == "synthetic_render_dir": which (patient, jaw) to
    # filter to. Leave blank to take the lexicographically first one.
    patient_id: str = ""
    jaw: str = ""
    # "gt" (only valid for synthetic_render_dir) | "vggt"
    pose_source: str = "gt"
    # Video / image folder sampling. Ignored for synthetic_render_dir.
    frame_stride: int = 5
    max_frames: int = 220
    # Hard cap on number of views actually consumed (after sampling).
    max_views: int = 80
    # Held-out fraction (0..1) for evaluation. 0 disables held-out eval.
    holdout_fraction: float = 0.1
    holdout_seed: int = 0


@dataclass
class InitConfig:
    """How the initial Gaussian cloud is produced."""

    # "vggt_unproject" | "random_in_bbox" | "sphere"
    strategy: str = "random_in_bbox"

    # random_in_bbox / sphere
    num_points: int = 50_000
    # sphere
    sphere_radius_factor: float = 0.5  # multiplied by bbox half-extent

    # vggt_unproject
    conf_quantile: float = 0.5
    voxel_downsample_size: float = 0.0  # 0 = auto (scene_scale / 1000)
    max_points: int = 200_000

    # Common: initial Gaussian scale = init_scale_k * mean nearest-neighbor dist
    init_scale_k: float = 1.0
    init_opacity: float = 0.1


@dataclass
class TrainerConfig:
    """Optimization knobs for the gsplat training loop."""

    iters: int = 7_000
    # 0 = DC color only (fast). 3 = full RGB spherical harmonics (slower).
    sh_degree: int = 0
    # Increase active SH degree by 1 every N iters (only if sh_degree > 0).
    sh_degree_interval: int = 1_000

    # Per-step photometric loss = (1 - ssim_lambda) * L1 + ssim_lambda * (1 - SSIM)
    ssim_lambda: float = 0.2

    # Densify / prune schedule. These mirror the 3DGS reference defaults but
    # are exposed because tight intraoral bboxes benefit from earlier prune.
    densify_from_iter: int = 500
    densify_until_iter: int = 5_000
    densify_every: int = 100
    reset_opacity_every: int = 3_000
    # If a Gaussian's mean-2D-gradient exceeds this, it's split/cloned.
    densify_grad_threshold: float = 0.0002

    # Held-out PSNR/SSIM/LPIPS evaluation cadence (in iters).
    eval_every: int = 1_000

    # 0 = autodetect. Otherwise use this explicit batch size (currently only
    # batch_size=1 is supported by the gsplat path we implement).
    batch_size: int = 1
    random_seed: int = 0


@dataclass
class OutputConfig:
    work_dir: str = "outputs/gsplat_run/default"


@dataclass
class GsplatConfig:
    input: InputConfig = field(default_factory=InputConfig)
    init: InitConfig = field(default_factory=InitConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    vggt: VGGTConfig = field(default_factory=VGGTConfig)


def _merge(cls, raw: dict[str, Any] | None):
    if not raw:
        return cls()
    return cls(**raw)


def load_gsplat_config(path: str | Path) -> GsplatConfig:
    """Load a YAML file into a :class:`GsplatConfig`."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    return GsplatConfig(
        input=_merge(InputConfig, raw.get("input")),
        init=_merge(InitConfig, raw.get("init")),
        trainer=_merge(TrainerConfig, raw.get("trainer")),
        output=_merge(OutputConfig, raw.get("output")),
        vggt=_merge(VGGTConfig, raw.get("vggt")),
    )
