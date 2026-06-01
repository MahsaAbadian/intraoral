"""
LoRA fine-tuning loop for Depth Anything 3.

The depth_anything_3 package ships a high-level inference wrapper
(``DepthAnything3``) around a torch nn.Module. For training we need direct
access to the underlying module so we can:
    (1) apply PEFT LoRA adapters to its attention projections,
    (2) run forward passes with gradients on,
    (3) extract a raw depth tensor we can supervise against GT.

We introspect the wrapper to find the inner ``nn.Module``. The probe order
tries the most likely attribute names; if DA3's internals shift in a future
release, the only place to adjust is ``_extract_trainable_module`` below.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tooth3d.synthetic_data.synthetic_dataset import SyntheticTeethDataset, collate_multiview
from tooth3d.models.base import autodetect_device
from tooth3d.models.depth_anything._bootstrap import ensure_xformers_stub
from tooth3d.training.config import TrainingConfig
from tooth3d.training.losses import (
    depth_metrics,
    gradient_loss,
    median_align_scale,
    silog_loss,
)


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _extract_trainable_module(wrapper: Any) -> nn.Module:
    """
    Pull the trainable torch ``nn.Module`` out of DA3's ``DepthAnything3`` wrapper.

    DA3's public API evolves between releases; if the candidate paths below
    no longer match, add the right attribute name here. The function raises
    a clear error pointing to this file when it can't find the module.
    """
    if isinstance(wrapper, nn.Module):
        return wrapper

    for attr in ("model", "net", "network", "_model", "module"):
        candidate = getattr(wrapper, attr, None)
        if isinstance(candidate, nn.Module):
            return candidate

    for attr in ("model", "net"):
        outer = getattr(wrapper, attr, None)
        if outer is None:
            continue
        for inner_attr in ("model", "net", "module"):
            inner = getattr(outer, inner_attr, None)
            if isinstance(inner, nn.Module):
                return inner

    raise RuntimeError(
        "Could not locate the underlying nn.Module on the DepthAnything3 wrapper.\n"
        "If you're on a different DA3 release, edit "
        "src/tooth3d/training/da3_finetune.py::_extract_trainable_module to "
        "point at the correct attribute (e.g. wrapper.depth_estimator)."
    )


def _normalize_imagenet(rgb: torch.Tensor) -> torch.Tensor:
    """``rgb`` is ``[..., 3, H, W]`` in [0, 1]."""
    mean = torch.tensor(_IMAGENET_MEAN, device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
    return (rgb - mean) / std


def _coerce_depth(output: Any) -> torch.Tensor:
    """
    Best-effort: turn whatever DA3's nn.Module returns into a depth tensor.

    Tries common shapes: a bare tensor, a dict containing 'depth' / 'disp' /
    'pred', or a tuple/list whose first element is the depth tensor.
    """
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        for key in ("depth", "pred_depth", "metric_depth", "disp", "pred", "logits"):
            if key in output and isinstance(output[key], torch.Tensor):
                return output[key]
    if isinstance(output, (list, tuple)) and output:
        if isinstance(output[0], torch.Tensor):
            return output[0]
    raise RuntimeError(
        f"Unrecognized DA3 forward() output type: {type(output)}. "
        "Adjust src/tooth3d/training/da3_finetune.py::_coerce_depth to match."
    )


class DA3Trainable:
    """
    Thin training-side wrapper around the DA3 inference adapter.

    Exposes:
        - ``self.module``: the inner ``nn.Module`` (LoRA-wrappable)
        - ``self.forward_depth(rgb)``: ``rgb [B, 3, H, W] (in [0,1])`` -> ``depth [B, H, W]``
    """

    def __init__(self, checkpoint: str, device: str = "auto") -> None:
        ensure_xformers_stub()

        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:
            raise RuntimeError(
                "depth_anything_3 must be installed to fine-tune DA3.\n"
                "  pip install awesome-depth-anything-3   # macOS / Apple Silicon\n"
                "  pip install depth-anything-3            # Linux + CUDA"
            ) from exc

        self.device = autodetect_device(device)
        self.wrapper = DepthAnything3.from_pretrained(checkpoint).to(self.device)
        self.module = _extract_trainable_module(self.wrapper)

    def forward_depth(self, rgb: torch.Tensor) -> torch.Tensor:
        """Run a training forward pass and return a depth-like tensor."""
        x = _normalize_imagenet(rgb)
        output = self.module(x)
        depth = _coerce_depth(output)
        if depth.dim() == 4 and depth.shape[1] == 1:
            depth = depth.squeeze(1)
        return depth


def apply_lora(module: nn.Module, lora_cfg) -> nn.Module:
    """
    Wrap ``module`` with PEFT LoRA adapters on the configured target modules.

    If ``peft`` isn't installed or no target modules match, the module is
    returned unchanged with all parameters trainable (i.e. full fine-tune).
    """
    try:
        from peft import LoraConfig as PEFTLoraConfig
        from peft import get_peft_model
    except ImportError:
        print("[warn] peft not installed; falling back to full fine-tune")
        return module

    peft_config = PEFTLoraConfig(
        r=lora_cfg.rank,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        target_modules=lora_cfg.target_modules,
        bias="none",
        task_type=None,
    )
    try:
        wrapped = get_peft_model(module, peft_config)
        wrapped.print_trainable_parameters()
        return wrapped
    except Exception as exc:
        print(f"[warn] LoRA wrap failed ({exc}); falling back to full fine-tune")
        return module


def _build_lr_schedule(optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _maybe_resize_pred(pred: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Bilinearly resize a depth prediction to match GT spatial size."""
    if pred.shape[-2:] == target_hw:
        return pred
    pred_4d = pred.unsqueeze(1) if pred.dim() == 3 else pred
    resized = F.interpolate(pred_4d, size=target_hw, mode="bilinear", align_corners=False)
    return resized.squeeze(1) if pred.dim() == 3 else resized


def _flatten_batch_views(t: torch.Tensor) -> torch.Tensor:
    """``[B, N, ...]`` -> ``[B*N, ...]``."""
    if t.dim() >= 2:
        shape = (t.shape[0] * t.shape[1],) + tuple(t.shape[2:])
        return t.reshape(shape)
    return t


def _compute_losses(pred_depth, gt_depth_mm, valid, loss_cfg, depth_scale_mm: float):
    """All shapes ``[B*N, H, W]``."""
    gt = gt_depth_mm / depth_scale_mm
    pred = pred_depth
    if pred.shape[-2:] != gt.shape[-2:]:
        pred = _maybe_resize_pred(pred, gt.shape[-2:])

    scale = median_align_scale(pred, gt, valid)
    pred_aligned = pred * scale.view(-1, 1, 1)

    loss_silog = silog_loss(pred_aligned, gt, valid, lambda_d=loss_cfg.silog_lambda)
    loss_grad = gradient_loss(pred_aligned, gt, valid)
    total = loss_cfg.silog_weight * loss_silog + loss_cfg.gradient_weight * loss_grad
    return total, {
        "loss": float(total.detach()),
        "silog": float(loss_silog.detach()),
        "grad": float(loss_grad.detach()),
    }


def train(config: TrainingConfig) -> Path:
    """
    Run a full fine-tuning training loop.

    Returns the path to the directory containing the final checkpoint.
    """
    work_dir = Path(config.logging.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        from torch.utils.tensorboard import SummaryWriter

        writer: SummaryWriter | None = SummaryWriter(work_dir / "tb")
    except ImportError:
        writer = None

    print(f"[init] device autodetect; loading DA3 from {config.model.checkpoint!r}")
    da3 = DA3Trainable(config.model.checkpoint, device=config.model.device)

    if config.lora.enabled:
        da3.module = apply_lora(da3.module, config.lora)
        da3.module = da3.module.to(da3.device)

    trainable_params = [p for p in da3.module.parameters() if p.requires_grad]
    print(f"[init] trainable params: {sum(p.numel() for p in trainable_params):,}")

    train_ds = SyntheticTeethDataset(
        config.data.synth_root,
        split="train",
        num_views=config.data.num_views,
        depth_scale=1.0,
        random_views=True,
    )
    val_ds = SyntheticTeethDataset(
        config.data.synth_root,
        split="val",
        num_views=config.data.num_views,
        depth_scale=1.0,
        random_views=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        collate_fn=collate_multiview,
        drop_last=True,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        collate_fn=collate_multiview,
        drop_last=False,
    )
    print(f"[init] train={len(train_ds)} val={len(val_ds)} (multi-view groups)")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.optim.lr,
        weight_decay=config.optim.weight_decay,
    )
    total_steps = max(1, config.optim.max_epochs * max(1, len(train_loader)))
    scheduler = _build_lr_schedule(optimizer, total_steps, config.optim.warmup_steps)

    use_amp = bool(config.optim.mixed_precision and da3.device == "cuda")
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    global_step = 0
    t0 = time.time()
    for epoch in range(config.optim.max_epochs):
        da3.module.train()
        for batch in train_loader:
            rgb = batch["rgb"].to(da3.device, non_blocking=True)
            depth_mm = batch["depth_mm"].to(da3.device, non_blocking=True)
            valid = batch["valid"].to(da3.device, non_blocking=True)

            rgb_flat = _flatten_batch_views(rgb)
            depth_flat = _flatten_batch_views(depth_mm)
            valid_flat = _flatten_batch_views(valid)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = da3.forward_depth(rgb_flat)
                loss, log_dict = _compute_losses(
                    pred, depth_flat, valid_flat, config.loss, config.data.depth_scale_mm
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, config.optim.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, config.optim.grad_clip)
                optimizer.step()
            scheduler.step()

            global_step += 1
            if global_step % config.logging.log_every == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                elapsed = time.time() - t0
                print(
                    f"[step {global_step:6d}] epoch={epoch} loss={log_dict['loss']:.4f} "
                    f"silog={log_dict['silog']:.4f} grad={log_dict['grad']:.4f} "
                    f"lr={lr_now:.2e} t={elapsed:.0f}s"
                )
                if writer is not None:
                    for k, v in log_dict.items():
                        writer.add_scalar(f"train/{k}", v, global_step)
                    writer.add_scalar("train/lr", lr_now, global_step)

            if config.logging.val_every_steps > 0 and global_step % config.logging.val_every_steps == 0:
                val_metrics = evaluate(da3, val_loader, config.data.depth_scale_mm)
                msg = " ".join(f"{k}={v:.4f}" for k, v in val_metrics.items())
                print(f"[val  {global_step:6d}] {msg}")
                if writer is not None:
                    for k, v in val_metrics.items():
                        writer.add_scalar(f"val/{k}", v, global_step)
                da3.module.train()

        if (epoch + 1) % config.logging.save_every_epochs == 0:
            ckpt_dir = work_dir / f"epoch_{epoch + 1:03d}"
            save_checkpoint(da3.module, ckpt_dir, config)

    final_dir = work_dir / "final"
    save_checkpoint(da3.module, final_dir, config)
    if writer is not None:
        writer.close()
    print(f"[done] final checkpoint at {final_dir}")
    return final_dir


@torch.no_grad()
def evaluate(da3: DA3Trainable, loader: DataLoader, depth_scale_mm: float) -> dict[str, float]:
    da3.module.eval()
    agg = {"abs_rel": 0.0, "rmse": 0.0, "delta_1_25": 0.0}
    n = 0
    for batch in loader:
        rgb = batch["rgb"].to(da3.device)
        depth_mm = batch["depth_mm"].to(da3.device)
        valid = batch["valid"].to(da3.device)

        rgb_flat = _flatten_batch_views(rgb)
        depth_flat = _flatten_batch_views(depth_mm)
        valid_flat = _flatten_batch_views(valid)

        pred = da3.forward_depth(rgb_flat)
        gt = depth_flat / depth_scale_mm
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = _maybe_resize_pred(pred, gt.shape[-2:])

        scale = median_align_scale(pred, gt, valid_flat)
        pred_aligned = pred * scale.view(-1, 1, 1)
        m = depth_metrics(pred_aligned, gt, valid_flat)
        for k, v in m.items():
            if not (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
                agg[k] += v
        n += 1

    if n == 0:
        return {k: float("nan") for k in agg}
    return {k: v / n for k, v in agg.items()}


def save_checkpoint(module: nn.Module, out_dir: Path, config: TrainingConfig) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    save_pretrained = getattr(module, "save_pretrained", None)
    if callable(save_pretrained):
        save_pretrained(str(out_dir))
    else:
        torch.save(module.state_dict(), out_dir / "state_dict.pt")

    import json

    (out_dir / "training_config.json").write_text(
        json.dumps(asdict(config), indent=2, default=str)
    )
    print(f"[save] {out_dir}")
