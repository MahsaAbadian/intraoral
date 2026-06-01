"""
Losses for monocular / multi-view depth fine-tuning.

Everything operates on torch tensors with shape conventions:
    pred / gt depth:  [B, H, W]  or  [B, N, H, W]   (positive scalars, 0 = invalid)
    valid mask:       same shape as depth, bool

For multi-view tensors ([B, N, H, W]) we collapse the view dim into the
batch dim internally so the same kernel works for both modes.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


_EPS = 1e-6


def _flatten_views(x: torch.Tensor) -> torch.Tensor:
    """Collapse a leading [B, N] into [B*N] if present."""
    if x.dim() == 4:
        b, n, h, w = x.shape
        return x.reshape(b * n, h, w)
    return x


def silog_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    lambda_d: float = 0.85,
    log_floor: float = 1e-3,
) -> torch.Tensor:
    """
    Scale-Invariant Log depth loss (Eigen et al., NIPS 2014).

    ``L = mean(d^2) - lambda * mean(d)^2``  where ``d = log(pred) - log(gt)``.

    ``lambda_d == 1.0`` makes it perfectly scale-invariant; the standard
    value (0.85) trades some invariance for sharper convergence.
    """
    pred = _flatten_views(pred).clamp_min(log_floor)
    gt = _flatten_views(gt).clamp_min(log_floor)
    valid = _flatten_views(valid).to(torch.bool)

    d = torch.log(pred) - torch.log(gt)
    if valid.any():
        d = d[valid]
        return d.pow(2).mean() - lambda_d * d.mean().pow(2)
    return pred.new_zeros(())


def gradient_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    log_floor: float = 1e-3,
) -> torch.Tensor:
    """
    L1 on the gradients of log depth, ignoring pixels next to invalid ones.

    Encourages predicted depth to keep tooth edges sharp; the absolute scale
    is handled by ``silog_loss``.
    """
    pred = _flatten_views(pred).clamp_min(log_floor)
    gt = _flatten_views(gt).clamp_min(log_floor)
    valid = _flatten_views(valid).to(torch.bool)

    log_pred = torch.log(pred)
    log_gt = torch.log(gt)

    dx_pred = log_pred[:, :, 1:] - log_pred[:, :, :-1]
    dy_pred = log_pred[:, 1:, :] - log_pred[:, :-1, :]
    dx_gt = log_gt[:, :, 1:] - log_gt[:, :, :-1]
    dy_gt = log_gt[:, 1:, :] - log_gt[:, :-1, :]

    vx = valid[:, :, 1:] & valid[:, :, :-1]
    vy = valid[:, 1:, :] & valid[:, :-1, :]

    losses = []
    if vx.any():
        losses.append((dx_pred - dx_gt).abs()[vx].mean())
    if vy.any():
        losses.append((dy_pred - dy_gt).abs()[vy].mean())
    if not losses:
        return pred.new_zeros(())
    return torch.stack(losses).mean()


def median_align_scale(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """
    Return a per-sample scalar ``s`` such that ``median(s * pred) == median(gt)``
    over valid pixels. Useful for plotting / metrics on relative-depth models.

    Shape: ``pred / gt / valid`` are ``[B, H, W]`` or ``[B, N, H, W]``.
    Output: per-leading-batch scalar.
    """
    pred = _flatten_views(pred)
    gt = _flatten_views(gt)
    valid = _flatten_views(valid).to(torch.bool)

    b = pred.shape[0]
    scales = pred.new_ones(b)
    for i in range(b):
        m = valid[i]
        if not m.any():
            continue
        ratio = gt[i][m].median() / pred[i][m].clamp_min(_EPS).median()
        scales[i] = ratio
    return scales


def rotation_chordal_loss(pred_R: torch.Tensor, gt_R: torch.Tensor) -> torch.Tensor:
    """Chordal distance between two batches of rotation matrices ``[B, 3, 3]``."""
    if pred_R.numel() == 0:
        return pred_R.new_zeros(())
    diff = (pred_R - gt_R).reshape(pred_R.shape[0], -1)
    return diff.norm(dim=-1).mean()


def translation_l1_loss(pred_t: torch.Tensor, gt_t: torch.Tensor) -> torch.Tensor:
    """L1 between two batches of translations ``[B, 3]``."""
    if pred_t.numel() == 0:
        return pred_t.new_zeros(())
    return (pred_t - gt_t).abs().mean()


def depth_metrics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    log_floor: float = 1e-3,
) -> dict[str, float]:
    """Standard monocular depth metrics, returned as Python floats."""
    pred = _flatten_views(pred).clamp_min(log_floor)
    gt = _flatten_views(gt).clamp_min(log_floor)
    valid = _flatten_views(valid).to(torch.bool)

    if not valid.any():
        return {"abs_rel": float("nan"), "rmse": float("nan"), "delta_1_25": float("nan")}

    p = pred[valid]
    g = gt[valid]

    abs_rel = ((p - g).abs() / g).mean().item()
    rmse = ((p - g).pow(2).mean().sqrt()).item()

    ratio = torch.maximum(p / g, g / p)
    delta_1_25 = (ratio < 1.25).float().mean().item()

    return {"abs_rel": abs_rel, "rmse": rmse, "delta_1_25": delta_1_25}
