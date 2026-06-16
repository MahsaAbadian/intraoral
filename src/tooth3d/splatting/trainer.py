"""
gsplat-based per-patient 3DGS training loop.

Inputs:
    * :class:`SplatScene` (built by ``dataset.from_*``).
    * :class:`GaussianInitParams` (built by ``init.init_from_points``).

Outputs (under ``trainer_cfg`` / ``output_cfg.work_dir``):
    * ``gaussians.ply``   — final checkpoint in 3DGS PLY format.
    * ``metrics.json``    — held-out PSNR/SSIM/(LPIPS) at intervals.
    * ``preview/``        — rendered held-out RGBs for sanity-checking.

This module imports ``gsplat`` lazily. Importing this file on a Mac
without gsplat installed is fine; only :func:`train_gsplat` will raise
the install hint.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tooth3d.splatting.config import GsplatConfig
from tooth3d.splatting.dataset import SplatScene
from tooth3d.splatting.init import GaussianInitParams
from tooth3d.splatting.metrics import compute_frame_metrics
from tooth3d.splatting.ply_io import write_gaussians_ply


_GSPLAT_HINT = (
    "gsplat is not installed in this venv.\n"
    "\n"
    "3DGS optimization requires CUDA. On a Linux + NVIDIA box:\n"
    "  bash scripts/setup_cluster.sh gsplat\n"
    "  source .venv/bin/activate\n"
)


def _import_gsplat():
    try:
        from gsplat.rendering import rasterization  # type: ignore[import-not-found]
        from gsplat.strategy import DefaultStrategy  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(_GSPLAT_HINT) from exc
    return rasterization, DefaultStrategy


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"  # MPS is not viable for gsplat kernels.


# ---------------------------------------------------------------------------
# Parameter container
# ---------------------------------------------------------------------------


class GaussianSplats(nn.Module):
    """Holds the trainable Gaussian parameters in 3DGS-canonical storage.

    Keys / shapes match what ``gsplat.strategy.DefaultStrategy`` expects:
        means      [N, 3]
        scales     [N, 3]   (log space)
        quats      [N, 4]   (unnormalized; gsplat normalizes inside the kernel)
        opacities  [N]      (logit space)
        sh0        [N, 1, 3]
        shN        [N, K-1, 3]  where K = (sh_degree + 1) ** 2
    """

    def __init__(self, init_params: GaussianInitParams) -> None:
        super().__init__()
        n = init_params.num_points

        sh0 = torch.from_numpy(init_params.sh_dc.copy()).float().unsqueeze(1)  # [N, 1, 3]
        sh_rest = init_params.sh_rest
        if sh_rest.shape[1] == 0:
            shN_tensor = torch.zeros(n, 0, 3, dtype=torch.float32)
        else:
            shN_tensor = torch.from_numpy(sh_rest.copy()).float()

        self.params = nn.ParameterDict(
            {
                "means": nn.Parameter(torch.from_numpy(init_params.means.copy()).float()),
                "scales": nn.Parameter(torch.from_numpy(init_params.log_scales.copy()).float()),
                "quats": nn.Parameter(torch.from_numpy(init_params.quats.copy()).float()),
                "opacities": nn.Parameter(torch.from_numpy(init_params.opacities.copy()).float()),
                "sh0": nn.Parameter(sh0),
                "shN": nn.Parameter(shN_tensor),
            }
        )
        self.sh_degree = int(init_params.sh_degree)

    @property
    def num_points(self) -> int:
        return int(self.params["means"].shape[0])

    def colors(self) -> torch.Tensor:
        """``[N, K, 3]`` SH coefficient stack (DC + higher)."""
        return torch.cat([self.params["sh0"], self.params["shN"]], dim=1)

    def to_storage(self) -> dict[str, np.ndarray]:
        """Detach-and-numpy each parameter, in PLY-storage layout."""
        return {
            "means": self.params["means"].detach().cpu().numpy().astype(np.float32),
            "quats": _normalized_quats(self.params["quats"])
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            "log_scales": self.params["scales"].detach().cpu().numpy().astype(np.float32),
            "opacities": self.params["opacities"].detach().cpu().numpy().astype(np.float32),
            "sh_dc": self.params["sh0"].detach().cpu().numpy()[:, 0, :].astype(np.float32),
            "sh_rest": self.params["shN"].detach().cpu().numpy().astype(np.float32),
        }


def _normalized_quats(q: torch.Tensor) -> torch.Tensor:
    return q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-9)


# ---------------------------------------------------------------------------
# Optimizer setup
# ---------------------------------------------------------------------------


def _build_optimizers(
    splats: GaussianSplats, scene_scale: float
) -> dict[str, torch.optim.Optimizer]:
    """Per-parameter Adam with the 3DGS reference learning-rate ratios.

    The ``means`` LR is scaled by ``scene_scale`` so the same config
    converges whether the scene is in millimeters or meters.
    """
    base = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    return {
        name: torch.optim.Adam([splats.params[name]], lr=lr, eps=1e-15)
        for name, lr in base.items()
    }


# ---------------------------------------------------------------------------
# Scene -> torch tensors on device
# ---------------------------------------------------------------------------


def _scene_to_tensors(scene: SplatScene, device: str):
    """Stack ``SplatScene`` arrays into per-view torch tensors on ``device``."""
    n = scene.num_views
    h, w = scene.image_size

    rgbs = torch.from_numpy(scene.rgbs).float().to(device) / 255.0  # [N, H, W, 3]
    Ks = torch.from_numpy(scene.Ks).float().to(device)  # [N, 3, 3]

    e34 = torch.from_numpy(scene.extrinsics).float().to(device)  # [N, 3, 4]
    e44 = torch.zeros(n, 4, 4, device=device, dtype=torch.float32)
    e44[:, :3, :] = e34
    e44[:, 3, 3] = 1.0

    return rgbs, Ks, e44, h, w


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def train_gsplat(
    scene: SplatScene,
    init_params: GaussianInitParams,
    cfg: GsplatConfig,
    log=print,
) -> Path:
    """Run the full per-patient 3DGS optimization.

    Returns the path to ``gaussians.ply``.
    """
    rasterization, DefaultStrategy = _import_gsplat()

    work_dir = Path(cfg.output.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = work_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    device = _pick_device()
    if device != "cuda":
        log(
            "WARNING: CUDA not available; gsplat kernels will run very slowly "
            "or crash on CPU. Run this stage on a CUDA box."
        )

    torch.manual_seed(int(cfg.trainer.random_seed))
    np.random.seed(int(cfg.trainer.random_seed))

    log(
        f"[scene] views={scene.num_views} image={scene.image_size} "
        f"scale={scene.scene_scale:.4f} init_points={init_params.num_points}"
    )

    train_scene, holdout_scene = scene.split_holdout(
        cfg.input.holdout_fraction, seed=cfg.input.holdout_seed
    )
    log(
        f"[split] train_views={train_scene.num_views} "
        f"holdout_views={holdout_scene.num_views}"
    )

    train_rgbs, train_Ks, train_E44, H, W = _scene_to_tensors(train_scene, device)
    if holdout_scene.num_views > 0:
        ho_rgbs, ho_Ks, ho_E44, _, _ = _scene_to_tensors(holdout_scene, device)
    else:
        ho_rgbs = ho_Ks = ho_E44 = None

    splats = GaussianSplats(init_params).to(device)
    optimizers = _build_optimizers(splats, scene.scene_scale)

    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=cfg.trainer.densify_grad_threshold,
        grow_scale3d=0.01,
        grow_scale2d=0.05,
        prune_scale3d=0.1,
        prune_scale2d=0.15,
        refine_start_iter=cfg.trainer.densify_from_iter,
        refine_stop_iter=cfg.trainer.densify_until_iter,
        reset_every=cfg.trainer.reset_opacity_every,
        refine_every=cfg.trainer.densify_every,
        verbose=False,
    )
    # gsplat's DefaultStrategy mutates this dict in place during densify/prune
    # (it does `params[name] = nn.Parameter(...)`), so we MUST pass the live
    # nn.ParameterDict, not a shallow copy.
    strategy.check_sanity(splats.params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=float(scene.scene_scale))

    metrics_log: list[dict] = []

    t0 = time.time()
    rng_view = np.random.default_rng(int(cfg.trainer.random_seed))
    n_train = train_scene.num_views

    log(f"[train] starting, iters={cfg.trainer.iters}, device={device}")
    for step in range(1, cfg.trainer.iters + 1):
        view_idx = int(rng_view.integers(0, n_train))
        gt = train_rgbs[view_idx]  # [H, W, 3]
        viewmat = train_E44[view_idx : view_idx + 1]  # [1, 4, 4]
        K = train_Ks[view_idx : view_idx + 1]  # [1, 3, 3]

        cur_sh_degree = _current_sh_degree(step, splats.sh_degree, cfg.trainer.sh_degree_interval)

        renders, _, info = rasterization(
            means=splats.params["means"],
            quats=splats.params["quats"],
            scales=torch.exp(splats.params["scales"]),
            opacities=torch.sigmoid(splats.params["opacities"]),
            colors=splats.colors(),
            viewmats=viewmat,
            Ks=K,
            width=W,
            height=H,
            # DC-only configs use sh_degree=0 with SH coeffs [N, 1, 3].
            # Passing sh_degree=None tells gsplat colors are post-activation RGB
            # [N, 3], which does not match our parameterization.
            sh_degree=cur_sh_degree,
            render_mode="RGB",
            packed=False,
        )
        pred = renders[0]  # [H, W, 3]

        loss = _photometric_loss(pred, gt, cfg.trainer.ssim_lambda)

        strategy.step_pre_backward(
            params=splats.params,
            optimizers=optimizers,
            state=strategy_state,
            step=step,
            info=info,
        )
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
        strategy.step_post_backward(
            params=splats.params,
            optimizers=optimizers,
            state=strategy_state,
            step=step,
            info=info,
            packed=False,
        )

        if step % 100 == 0 or step == 1:
            log(
                f"[step {step:6d}/{cfg.trainer.iters}] loss={loss.item():.4f} "
                f"N={splats.num_points} "
                f"t={time.time() - t0:.0f}s"
            )

        if (
            cfg.trainer.eval_every > 0
            and step % cfg.trainer.eval_every == 0
            and ho_rgbs is not None
        ):
            m = _evaluate(
                splats, ho_rgbs, ho_Ks, ho_E44, W, H, rasterization, preview_dir, step
            )
            m["step"] = step
            m["num_points"] = splats.num_points
            metrics_log.append(m)
            log(
                f"[eval  {step:6d}] psnr={m['psnr']:.2f} ssim={m['ssim']:.3f} "
                f"lpips={m['lpips'] if m['lpips'] is not None else 'n/a'}"
            )
            (work_dir / "metrics.json").write_text(json.dumps(metrics_log, indent=2))

    # ----- final save -----
    if ho_rgbs is not None and cfg.trainer.eval_every > 0:
        m = _evaluate(
            splats,
            ho_rgbs,
            ho_Ks,
            ho_E44,
            W,
            H,
            rasterization,
            preview_dir,
            step=cfg.trainer.iters,
        )
        m["step"] = cfg.trainer.iters
        m["num_points"] = splats.num_points
        m["final"] = True
        metrics_log.append(m)
        (work_dir / "metrics.json").write_text(json.dumps(metrics_log, indent=2))

    storage = splats.to_storage()
    ply_path = work_dir / "gaussians.ply"
    write_gaussians_ply(
        ply_path,
        means=storage["means"],
        quats=storage["quats"],
        log_scales=storage["log_scales"],
        opacities=storage["opacities"],
        sh_dc=storage["sh_dc"],
        sh_rest=storage["sh_rest"],
    )

    # Persist the training config alongside the checkpoint for reproducibility.
    (work_dir / "training_config.json").write_text(
        json.dumps(asdict(cfg), indent=2, default=str)
    )

    log(f"[done] wrote {ply_path} ({splats.num_points} gaussians)")
    return ply_path


# ---------------------------------------------------------------------------
# Loss + SH-degree warmup + eval
# ---------------------------------------------------------------------------


def _photometric_loss(pred: torch.Tensor, gt: torch.Tensor, ssim_lambda: float) -> torch.Tensor:
    """``(1 - lambda) * L1 + lambda * (1 - SSIM)`` over ``[H, W, 3]`` images."""
    l1 = F.l1_loss(pred, gt)
    if ssim_lambda <= 0.0:
        return l1
    ssim_v = _ssim_loss_term(pred, gt)
    return (1.0 - ssim_lambda) * l1 + ssim_lambda * (1.0 - ssim_v)


def _ssim_loss_term(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """SSIM in the training loop (kept differentiable, single-scale, 11x11)."""
    pred_chw = pred.permute(2, 0, 1).unsqueeze(0)
    gt_chw = gt.permute(2, 0, 1).unsqueeze(0)
    window_size = 11
    sigma = 1.5

    coords = torch.arange(window_size, device=pred.device, dtype=pred.dtype) - (
        window_size - 1
    ) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window = (g[:, None] @ g[None, :]).expand(3, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    mu_p = F.conv2d(pred_chw, window, padding=pad, groups=3)
    mu_g = F.conv2d(gt_chw, window, padding=pad, groups=3)
    mu_p2 = mu_p * mu_p
    mu_g2 = mu_g * mu_g
    mu_pg = mu_p * mu_g

    sigma_p2 = F.conv2d(pred_chw * pred_chw, window, padding=pad, groups=3) - mu_p2
    sigma_g2 = F.conv2d(gt_chw * gt_chw, window, padding=pad, groups=3) - mu_g2
    sigma_pg = F.conv2d(pred_chw * gt_chw, window, padding=pad, groups=3) - mu_pg

    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    ssim_map = ((2 * mu_pg + c1) * (2 * sigma_pg + c2)) / (
        (mu_p2 + mu_g2 + c1) * (sigma_p2 + sigma_g2 + c2)
    )
    return ssim_map.mean()


def _current_sh_degree(step: int, max_sh_degree: int, interval: int) -> int:
    if max_sh_degree <= 0:
        return 0
    d = min(max_sh_degree, step // max(1, interval))
    return int(max(0, d))


@torch.no_grad()
def _evaluate(
    splats: GaussianSplats,
    rgbs: torch.Tensor,
    Ks: torch.Tensor,
    viewmats: torch.Tensor,
    width: int,
    height: int,
    rasterization,
    preview_dir: Path,
    step: int,
) -> dict:
    """Average PSNR / SSIM / (LPIPS) over the held-out views.

    Writes the first held-out render to ``preview_dir`` so quality progress
    is visually inspectable during long training runs.
    """
    n = rgbs.shape[0]
    psnrs: list[float] = []
    ssims: list[float] = []
    lpipses: list[float] = []
    for i in range(n):
        renders, _, _ = rasterization(
            means=splats.params["means"],
            quats=splats.params["quats"],
            scales=torch.exp(splats.params["scales"]),
            opacities=torch.sigmoid(splats.params["opacities"]),
            colors=splats.colors(),
            viewmats=viewmats[i : i + 1],
            Ks=Ks[i : i + 1],
            width=width,
            height=height,
            sh_degree=splats.sh_degree,
            render_mode="RGB",
            packed=False,
        )
        pred = renders[0].clamp(0.0, 1.0)
        m = compute_frame_metrics(pred, rgbs[i])
        psnrs.append(m.psnr)
        ssims.append(m.ssim)
        if m.lpips is not None:
            lpipses.append(m.lpips)
        if i == 0:
            _save_preview_png(preview_dir / f"step_{step:06d}_view_00.png", pred)
            _save_preview_png(preview_dir / f"step_{step:06d}_view_00_gt.png", rgbs[i])

    return {
        "psnr": float(np.mean(psnrs)) if psnrs else float("nan"),
        "ssim": float(np.mean(ssims)) if ssims else float("nan"),
        "lpips": float(np.mean(lpipses)) if lpipses else None,
    }


def _save_preview_png(path: Path, rgb_hw3: torch.Tensor) -> None:
    arr = (rgb_hw3.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    # PIL is already a transitive dep via existing modules; reuse it.
    from PIL import Image

    Image.fromarray(arr).save(str(path))
