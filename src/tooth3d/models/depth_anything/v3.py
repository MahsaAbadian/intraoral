from __future__ import annotations

import numpy as np

from tooth3d.camera.intrinsics import (
    apply_da3_metric_depth_scale,
    average_focal_from_intrinsics,
    pinhole_intrinsics,
)
from tooth3d.models.base import DepthModel, MultiViewPrediction, autodetect_device
from tooth3d.models.depth_anything._bootstrap import ensure_xformers_stub

__all__ = ["DepthAnythingV3Model", "MultiViewPrediction"]


_DA3_INSTALL_HINT = (
    "Depth Anything 3 (real V3) is not installed.\n"
    "Recommended (Linux + CUDA, shared .venv):\n"
    "  bash scripts/setup_cluster.sh da3\n"
    "  source .venv/bin/activate\n"
    "\n"
    "Alternative (Mac / no CUDA):\n"
    "  pip install -r requirements.txt\n"
    "  pip install awesome-depth-anything-3\n"
)


class DepthAnythingV3Model(DepthModel):
    """
    Real Depth Anything 3 wrapper.

    Uses the official `depth_anything_3` package. Supports both:
      - single-image depth (via `predict_depth(rgb)`),
      - multi-view depth + camera poses (via `predict_multiview(rgbs)`),
        which is the recommended path for 3D reconstruction.

    Recommended checkpoints for our use case:
      - depth-anything/DA3METRIC-LARGE  (monocular metric depth - simplest)
      - depth-anything/DA3-LARGE-1.1    (multi-view depth + pose)
      - depth-anything/DA3NESTED-GIANT-LARGE-1.1 (flagship, heavy)
    """

    def __init__(
        self,
        checkpoint: str,
        device: str = "auto",
        lora_adapter_path: str | None = None,
        focal_length_px: float | None = None,
        focal_length_35mm: float | None = None,
        focal_length_mm: float | None = None,
        sensor_width_mm: float | None = None,
        metric_depth_divisor: float = 300.0,
    ) -> None:
        ensure_xformers_stub()
        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:
            raise RuntimeError(_DA3_INSTALL_HINT) from exc

        import torch

        self.device = autodetect_device(device)
        self._torch = torch
        self.checkpoint = checkpoint
        self.focal_length_px = focal_length_px
        self.focal_length_35mm = focal_length_35mm
        self.focal_length_mm = focal_length_mm
        self.sensor_width_mm = sensor_width_mm
        self.metric_depth_divisor = float(metric_depth_divisor)
        self.model = DepthAnything3.from_pretrained(checkpoint).to(self.device)
        if lora_adapter_path:
            self._apply_lora_adapter(lora_adapter_path)
        try:
            self.model.eval()
        except AttributeError:
            pass

    def _apply_lora_adapter(self, adapter_path: str) -> None:
        """Load a PEFT LoRA adapter directory onto the underlying DA3 nn.Module.

        Mirrors the introspection used in ``tooth3d.training.da3_finetune``; if
        DA3's internals change in a future release, update
        ``_extract_trainable_module`` in that file instead of duplicating here.
        """
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError(
                "Loading a LoRA adapter requires `peft`. Install it with:\n"
                "  pip install peft"
            ) from exc

        from tooth3d.training.da3_finetune import _extract_trainable_module

        inner = _extract_trainable_module(self.model)
        wrapped = PeftModel.from_pretrained(inner, adapter_path).to(self.device)
        for attr in ("model", "net", "network", "_model", "module"):
            if getattr(self.model, attr, None) is inner:
                setattr(self.model, attr, wrapped)
                return
        raise RuntimeError(
            "Loaded the LoRA adapter but couldn't re-attach it to the DA3 wrapper. "
            "Adjust DepthAnythingV3Model._apply_lora_adapter to match your "
            "depth_anything_3 release."
        )

    def predict_depth(self, rgb: np.ndarray) -> np.ndarray:
        """
        Single-image relative depth, normalized to [0, 1] to keep the
        existing pipeline drop-in compatible.

        For real 3D reconstruction with DA3, prefer `predict_multiview`.
        """
        prediction = self.model.inference([rgb])
        depth_np = np.asarray(prediction.depth)[0].astype(np.float32)

        depth_np -= depth_np.min()
        denom = depth_np.max()
        if denom > 1e-8:
            depth_np /= denom
        return depth_np

    def _has_exif_focal(self) -> bool:
        if self.focal_length_px is not None:
            return True
        if self.focal_length_35mm is not None:
            return True
        return (
            self.focal_length_mm is not None and self.sensor_width_mm is not None
        )

    def _uses_da3_metric_formula(self) -> bool:
        """True for DA3METRIC-LARGE only (not nested / multi-view checkpoints)."""
        name = self.checkpoint.upper()
        if "NESTED" in name:
            return False
        return "METRIC" in name

    def _exif_intrinsics_at(self, width: int, height: int) -> np.ndarray:
        return pinhole_intrinsics(
            width,
            height,
            focal_length_px=self.focal_length_px,
            focal_length_35mm=self.focal_length_35mm,
            focal_length_mm=self.focal_length_mm,
            sensor_width_mm=self.sensor_width_mm,
        )

    def predict_multiview(self, rgbs: list[np.ndarray]) -> MultiViewPrediction:
        """
        Run DA3 inference on a list of frames and return depth + camera poses.

        Focal handling depends on the checkpoint:

        * Monocular metric (``DA3METRIC-LARGE``): we trust the EXIF focal. Depth
          is scaled to meters via ``focal_px * net_output / metric_depth_divisor``
          and ``intrinsics`` are *overridden* with the EXIF ``K`` (computed at the
          processed resolution) so downstream unprojection uses the same focal.
        * Multi-view (``DA3-LARGE-1.1`` / nested): the model predicts its own
          self-consistent depth + poses + intrinsics. Passing EXIF intrinsics is
          a no-op upstream and would break that consistency, so we leave the
          model's intrinsics untouched.
        """
        prediction = self.model.inference(rgbs)

        def _to_np(x):
            return None if x is None else np.asarray(x)

        depth = np.asarray(prediction.depth).astype(np.float32)
        intrinsics = _to_np(getattr(prediction, "intrinsics", None))

        if self._uses_da3_metric_formula() and self._has_exif_focal():
            # processed resolution that depth / processed_images are at
            h, w = depth.shape[-2], depth.shape[-1]
            K = self._exif_intrinsics_at(w, h)
            focal_px = float(average_focal_from_intrinsics(K))
            depth = apply_da3_metric_depth_scale(
                depth, focal_px, self.metric_depth_divisor
            )
            intrinsics = np.stack([K for _ in range(depth.shape[0])], axis=0).astype(
                np.float32
            )

        return MultiViewPrediction(
            depth=depth,
            conf=_to_np(getattr(prediction, "conf", None)),
            intrinsics=intrinsics,
            extrinsics=_to_np(getattr(prediction, "extrinsics", None)),
            processed_images=np.asarray(prediction.processed_images),
        )
