from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str
    checkpoint: str
    device: str = "cpu"
    # VGGT-Omega-specific knobs (ignored by other models).
    image_resolution: int = 512
    enable_alignment: bool = False
    # `balanced` keeps total token count near image_resolution**2 (default in
    # the upstream demo). `max_size` resizes the longest side to
    # image_resolution and produces ~30-45 percent fewer tokens, which is
    # the cheapest way to drop VGGT-Omega memory / latency on small GPUs / MPS.
    load_mode: str = "balanced"
    # DA3-specific: path to a PEFT LoRA adapter directory produced by the
    # fine-tuning pipeline (scripts/train_da3_finetune.py). When set, the
    # adapter is applied on top of the base checkpoint at load time.
    lora_adapter_path: str | None = None
    # Phone / EXIF focal length for metric depth and fusion intrinsics.
    # Use one of: focal_length_px, focal_length_35mm, or (focal_length_mm +
    # sensor_width_mm). Values apply per input frame resolution (e.g. 1280 for
    # 720×1280 portrait video). See tooth3d.camera.intrinsics.
    focal_length_px: float | None = None
    focal_length_35mm: float | None = None
    focal_length_mm: float | None = None
    sensor_width_mm: float | None = None
    # DA3METRIC-LARGE: metric_depth = focal_px * net_output / metric_depth_divisor
    metric_depth_divisor: float = 300.0


@dataclass
class ReconstructionConfig:
    fov_deg: float = 70.0
    min_depth_m: float = 0.03
    max_depth_m: float = 0.25
    invert_depth: bool = True
    voxel_length: float = 0.0015
    sdf_trunc: float = 0.004
    depth_trunc_m: float = 0.30
    # Which fusion algorithm to use in the multi-view pipeline:
    #   - "tsdf":      ScalableTSDFVolume integration (requires sub-voxel-
    #                  accurate poses). Default; best for DA3.
    #   - "unproject": per-view depth unprojection + concatenated point
    #                  cloud (HF-demo-style). Robust to small pose error;
    #                  recommended for VGGT-Omega.
    fusion_method: str = "tsdf"
    # Used by fusion_method=="unproject": drop pixels below this per-frame
    # confidence quantile. 0 disables.
    conf_quantile: float = 0.5
    # Used by fusion_method=="unproject" meshing: "poisson" | "ball_pivoting" | "none".
    mesh_method: str = "poisson"


@dataclass
class PipelineConfig:
    input_path: str
    work_dir: str
    frame_stride: int = 5
    max_frames: int = 250
    reconstruction: ReconstructionConfig = field(default_factory=ReconstructionConfig)


@dataclass
class AppConfig:
    model: ModelConfig
    pipeline: PipelineConfig


def _merge_reconstruction(raw: dict[str, Any]) -> ReconstructionConfig:
    return ReconstructionConfig(**raw) if raw else ReconstructionConfig()


def _normalize_pipeline_keys(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Accept either `input_path` (new) or `input_video` (legacy) in the YAML.
    """
    result = dict(raw)
    if "input_path" not in result:
        if "input_video" in result:
            result["input_path"] = result.pop("input_video")
        elif "input_folder" in result:
            result["input_path"] = result.pop("input_folder")
    else:
        result.pop("input_video", None)
        result.pop("input_folder", None)
    return result


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    model_raw = raw.get("model", {})
    pipeline_raw = raw.get("pipeline", {})

    reconstruction_raw = pipeline_raw.get("reconstruction", {})
    pipeline_raw = _normalize_pipeline_keys(pipeline_raw)
    pipeline_raw["reconstruction"] = _merge_reconstruction(reconstruction_raw)

    return AppConfig(
        model=ModelConfig(**model_raw),
        pipeline=PipelineConfig(**pipeline_raw),
    )
