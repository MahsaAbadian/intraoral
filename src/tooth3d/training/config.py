"""
Training-side config dataclasses for DA3 fine-tuning.

Kept separate from ``tooth3d.config`` so that the training stack's heavier
dependencies don't leak into inference-time imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    synth_root: str = "data/synth_teeth3ds"
    num_views: int = 2
    batch_size: int = 4
    num_workers: int = 2
    depth_scale_mm: float = 1000.0


@dataclass
class LoraConfig:
    enabled: bool = True
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["qkv", "q_proj", "k_proj", "v_proj", "proj"]
    )


@dataclass
class OptimConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-4
    max_epochs: int = 5
    warmup_steps: int = 200
    grad_clip: float = 1.0
    mixed_precision: bool = True


@dataclass
class LossConfig:
    silog_weight: float = 1.0
    silog_lambda: float = 0.85
    gradient_weight: float = 0.5
    pose_rot_weight: float = 0.0
    pose_t_weight: float = 0.0


@dataclass
class ModelTrainConfig:
    checkpoint: str = "depth-anything/DA3-LARGE-1.1"
    device: str = "auto"
    image_size: int = 518


@dataclass
class LoggingConfig:
    work_dir: str = "outputs/da3_finetune"
    log_every: int = 20
    val_every_steps: int = 500
    save_every_epochs: int = 1


@dataclass
class TrainingConfig:
    model: ModelTrainConfig = field(default_factory=ModelTrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _merge(cls, raw: dict[str, Any] | None):
    if not raw:
        return cls()
    return cls(**raw)


def load_training_config(path: str | Path) -> TrainingConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    return TrainingConfig(
        model=_merge(ModelTrainConfig, raw.get("model")),
        data=_merge(DataConfig, raw.get("data")),
        lora=_merge(LoraConfig, raw.get("lora")),
        optim=_merge(OptimConfig, raw.get("optim")),
        loss=_merge(LossConfig, raw.get("loss")),
        logging=_merge(LoggingConfig, raw.get("logging")),
    )
