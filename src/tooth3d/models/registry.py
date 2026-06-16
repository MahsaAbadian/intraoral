from __future__ import annotations

from tooth3d.config import ModelConfig
from tooth3d.models.base import DepthModel


MULTIVIEW_CAPABLE_MODELS = {"depth_anything_v3", "vggt_omega"}


def build_depth_model(config: ModelConfig) -> DepthModel:
    # Imports are deferred per-model so that, e.g., the VGGT-Omega / 3DGS
    # pipeline never needs the Depth-Anything adapters (and their heavy
    # `transformers` / `depth_anything_3` deps). This keeps the gsplat venv
    # minimal and avoids unrelated import failures.
    if config.name == "depth_anything_v2":
        from tooth3d.models.depth_anything.v2 import DepthAnythingV2Model

        return DepthAnythingV2Model(checkpoint=config.checkpoint, device=config.device)
    if config.name == "depth_anything_v3":
        from tooth3d.models.depth_anything.v3 import DepthAnythingV3Model

        return DepthAnythingV3Model(
            checkpoint=config.checkpoint,
            device=config.device,
            lora_adapter_path=config.lora_adapter_path,
            focal_length_px=config.focal_length_px,
            focal_length_35mm=config.focal_length_35mm,
            focal_length_mm=config.focal_length_mm,
            sensor_width_mm=config.sensor_width_mm,
            metric_depth_divisor=config.metric_depth_divisor,
        )
    if config.name == "vggt_omega":
        from tooth3d.models.vggt_omega.model import VGGTOmegaModel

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
