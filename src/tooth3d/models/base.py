from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class DepthModel(ABC):
    @abstractmethod
    def predict_depth(self, rgb: np.ndarray) -> np.ndarray:
        """Return normalized depth in [0, 1], shape [H, W]."""


@dataclass
class MultiViewPrediction:
    """
    Shared output container for multi-view 3D models (DA3, VGGT-Omega, ...).

    All arrays follow OpenCV / COLMAP conventions (camera-from-world extrinsics).
    """

    depth: np.ndarray              # [N, H, W] float32, metric meters when available
    conf: np.ndarray | None        # [N, H, W] float32 confidence (optional)
    intrinsics: np.ndarray | None  # [N, 3, 3] float32
    extrinsics: np.ndarray | None  # [N, 3, 4] float32 (world-to-camera, OpenCV/COLMAP)
    processed_images: np.ndarray   # [N, H, W, 3] uint8, as fed to the model


def autodetect_device(preferred: str | None = None) -> str:
    """
    Return a usable torch device string.

    Preference order: explicit ``preferred`` -> ``cuda`` -> ``mps`` -> ``cpu``.
    """
    import torch

    if preferred and preferred != "auto":
        return preferred

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"
