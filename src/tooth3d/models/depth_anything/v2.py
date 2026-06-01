from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from tooth3d.models.base import DepthModel


class DepthAnythingV2Model(DepthModel):
    """
    Wrapper for Depth Anything V2 checkpoints served through Hugging Face transformers.

    Example checkpoints:
      - depth-anything/Depth-Anything-V2-Small-hf
      - depth-anything/Depth-Anything-V2-Base-hf
      - depth-anything/Depth-Anything-V2-Large-hf
    """

    def __init__(self, checkpoint: str, device: str = "cpu") -> None:
        self.device = device
        try:
            self.processor = AutoImageProcessor.from_pretrained(
                checkpoint,
                trust_remote_code=True,
            )
            self.model = AutoModelForDepthEstimation.from_pretrained(
                checkpoint,
                trust_remote_code=True,
            ).to(device)
        except ImportError as exc:
            raise RuntimeError(
                "Depth Anything V2 requires optional vision dependencies. "
                "Install them with: pip install torchvision"
            ) from exc
        self.model.eval()

    def predict_depth(self, rgb: np.ndarray) -> np.ndarray:
        image = Image.fromarray(rgb)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted = outputs.predicted_depth
            upsampled = F.interpolate(
                predicted.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth = upsampled.detach().cpu().numpy().astype(np.float32)
        depth -= depth.min()
        depth /= depth.max() + 1e-8
        return depth
