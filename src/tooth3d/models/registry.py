from __future__ import annotations

from tooth3d.config import ModelConfig
from tooth3d.models.base import DepthModel
from tooth3d.models.depth_anything.v2 import DepthAnythingV2Model
from tooth3d.models.depth_anything.v3 import DepthAnythingV3Model
from tooth3d.models.vggt_omega.model import VGGTOmegaModel


MULTIVIEW_CAPABLE_MODELS = {"depth_anything_v3", "vggt_omega"}


def build_depth_model(config: ModelConfig) -> DepthModel:
    if config.name == "depth_anything_v2":
        return DepthAnythingV2Model(checkpoint=config.checkpoint, device=config.device)
    if config.name == "depth_anything_v3":
        return DepthAnythingV3Model(
            checkpoint=config.checkpoint,
            device=config.device,
            lora_adapter_path=config.lora_adapter_path,
        )
    if config.name == "vggt_omega":
        return VGGTOmegaModel(
            checkpoint=config.checkpoint,
            device=config.device,
            image_resolution=config.image_resolution,
            enable_alignment=config.enable_alignment,
            load_mode=config.load_mode,
        )
    raise ValueError(
        f"Unknown model '{config.name}'. "
        "Add it in tooth3d/models/registry.py to experiment with more models."
    )
