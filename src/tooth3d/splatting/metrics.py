"""
Per-image quality metrics for held-out 3DGS evaluation.

PSNR / SSIM are computed with plain PyTorch (so they work the same on
CUDA, MPS, or CPU). LPIPS is optional — we only compute it when the
``lpips`` package is importable, otherwise we skip it gracefully.

All functions accept ``[H, W, 3]`` float tensors in ``[0, 1]``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class FrameMetrics:
    psnr: float
    ssim: float
    lpips: float | None = None


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------


def psnr(pred: torch.Tensor, gt: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, gt)
    if mse.item() <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((max_val ** 2) / mse.item()))


# ---------------------------------------------------------------------------
# SSIM (single-scale, 11x11 Gaussian window) — same formulation as the 3DGS
# reference / scikit-image, but on torch tensors so it stays on-device.
# ---------------------------------------------------------------------------


def _gaussian_window(window_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return g


def _ssim_2d(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
    """``pred``/``gt`` are ``[3, H, W]`` in ``[0, 1]``."""
    if pred.shape != gt.shape:
        raise ValueError(f"SSIM shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    device, dtype = pred.device, pred.dtype
    window_1d = _gaussian_window(window_size, sigma, device, dtype)
    window_2d = window_1d[:, None] @ window_1d[None, :]
    window = window_2d.expand(3, 1, window_size, window_size).contiguous()

    pred = pred.unsqueeze(0)
    gt = gt.unsqueeze(0)
    pad = window_size // 2

    mu_p = F.conv2d(pred, window, padding=pad, groups=3)
    mu_g = F.conv2d(gt, window, padding=pad, groups=3)
    mu_p2 = mu_p * mu_p
    mu_g2 = mu_g * mu_g
    mu_pg = mu_p * mu_g

    sigma_p2 = F.conv2d(pred * pred, window, padding=pad, groups=3) - mu_p2
    sigma_g2 = F.conv2d(gt * gt, window, padding=pad, groups=3) - mu_g2
    sigma_pg = F.conv2d(pred * gt, window, padding=pad, groups=3) - mu_pg

    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    ssim_map = ((2 * mu_pg + c1) * (2 * sigma_pg + c2)) / (
        (mu_p2 + mu_g2 + c1) * (sigma_p2 + sigma_g2 + c2)
    )
    return float(ssim_map.mean().item())


# ---------------------------------------------------------------------------
# Optional LPIPS
# ---------------------------------------------------------------------------


class _LPIPSCache:
    """Lazy global LPIPS module so we don't reload the VGG weights per frame."""

    _model = None
    _device: str | None = None

    @classmethod
    def get(cls, device: str):
        try:
            import lpips  # type: ignore[import-not-found]
        except ImportError:
            return None
        if cls._model is None or cls._device != device:
            cls._model = lpips.LPIPS(net="vgg", verbose=False).to(device)
            cls._model.eval()
            cls._device = device
        return cls._model


def lpips_score(pred: torch.Tensor, gt: torch.Tensor) -> float | None:
    """``pred``/``gt`` are ``[3, H, W]`` in ``[0, 1]``."""
    model = _LPIPSCache.get(str(pred.device))
    if model is None:
        return None
    with torch.no_grad():
        # LPIPS expects [N, 3, H, W] in [-1, 1].
        x = (pred.unsqueeze(0) * 2.0 - 1.0).clamp(-1.0, 1.0)
        y = (gt.unsqueeze(0) * 2.0 - 1.0).clamp(-1.0, 1.0)
        return float(model(x, y).item())


# ---------------------------------------------------------------------------
# Combined per-frame
# ---------------------------------------------------------------------------


def compute_frame_metrics(
    pred_hw3: torch.Tensor,
    gt_hw3: torch.Tensor,
    compute_lpips: bool = True,
) -> FrameMetrics:
    """Compute all metrics for a single rendered frame.

    Args:
        pred_hw3: ``[H, W, 3]`` float in ``[0, 1]``.
        gt_hw3:   ``[H, W, 3]`` float in ``[0, 1]``.
        compute_lpips: turn off to skip LPIPS even if the package is installed.

    Returns: a :class:`FrameMetrics` with ``lpips=None`` when the package is
    missing (or ``compute_lpips=False``).
    """
    if pred_hw3.shape != gt_hw3.shape:
        raise ValueError(
            f"frame shape mismatch: pred {pred_hw3.shape} vs gt {gt_hw3.shape}"
        )
    pred_chw = pred_hw3.permute(2, 0, 1).contiguous().clamp(0.0, 1.0)
    gt_chw = gt_hw3.permute(2, 0, 1).contiguous().clamp(0.0, 1.0)

    psnr_val = psnr(pred_chw, gt_chw)
    ssim_val = _ssim_2d(pred_chw, gt_chw)
    lp_val = lpips_score(pred_chw, gt_chw) if compute_lpips else None
    return FrameMetrics(psnr=psnr_val, ssim=ssim_val, lpips=lp_val)
