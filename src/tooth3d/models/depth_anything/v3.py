from __future__ import annotations

import numpy as np

from tooth3d.models.base import DepthModel, MultiViewPrediction, autodetect_device
from tooth3d.models.depth_anything._bootstrap import ensure_xformers_stub

__all__ = ["DepthAnythingV3Model", "MultiViewPrediction"]


_DA3_INSTALL_HINT = (
    "Depth Anything 3 (real V3) is not installed.\n"
    "Recommended (Mac / no CUDA):\n"
    "  python3.11 -m venv .venv-da3 && source .venv-da3/bin/activate\n"
    "  pip install -r requirements.txt\n"
    "  pip install awesome-depth-anything-3\n"
    "\n"
    "Alternative (Linux + CUDA):\n"
    "  pip install xformers 'torch>=2' torchvision\n"
    "  pip install depth-anything-3\n"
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
    ) -> None:
        ensure_xformers_stub()
        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:
            raise RuntimeError(_DA3_INSTALL_HINT) from exc

        import torch

        self.device = autodetect_device(device)
        self._torch = torch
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

    def predict_multiview(self, rgbs: list[np.ndarray]) -> MultiViewPrediction:
        """
        Run DA3 inference on a list of frames and return depth + camera poses.
        """
        prediction = self.model.inference(rgbs)

        def _to_np(x):
            return None if x is None else np.asarray(x)

        return MultiViewPrediction(
            depth=np.asarray(prediction.depth).astype(np.float32),
            conf=_to_np(getattr(prediction, "conf", None)),
            intrinsics=_to_np(getattr(prediction, "intrinsics", None)),
            extrinsics=_to_np(getattr(prediction, "extrinsics", None)),
            processed_images=np.asarray(prediction.processed_images),
        )
