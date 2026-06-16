"""
Stub API for sim-to-real RGB translators.

A translator maps an ``[H, W, 3]`` uint8 image (or a batch of them) from
one appearance domain to another. The default :class:`IdentityTranslator`
is a no-op — useful as a baseline and as the "no translator wired up
yet" fallback for the 3DGS pipeline.

TODO (Stage 4): add a CycleGAN-style :class:`CycleGANTranslator` that
wraps a trained checkpoint. Reference recipes:

  * CUT (https://github.com/taesungp/contrastive-unpaired-translation) —
    lightweight, unpaired, good for ~1000-frame real-domain pools.
  * Pix2Pix (paired) — only feasible if you can build matched
    (synthetic, real) pairs via per-pixel correspondence.

The trainer entry point should live in this module so that
``configs/sim2real.yaml`` + ``scripts/train_sim2real.py`` map 1:1 to it
(mirroring the DA3 fine-tune layout).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ImageTranslator(ABC):
    """Abstract RGB image translator.

    Implementations should be stateless after ``__init__`` (i.e. load
    weights once, then translate as a pure function) so the same
    instance can be reused across many views.
    """

    @abstractmethod
    def translate(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Map a single ``[H, W, 3]`` uint8 image to another ``[H, W, 3]`` uint8."""

    def translate_batch(self, rgbs: list[np.ndarray]) -> list[np.ndarray]:
        """Default per-image loop; override if your backend batches efficiently."""
        return [self.translate(rgb) for rgb in rgbs]


class IdentityTranslator(ImageTranslator):
    """No-op translator. Returned by default until Stage 4 is wired up."""

    def translate(self, rgb_uint8: np.ndarray) -> np.ndarray:
        if rgb_uint8.dtype != np.uint8 or rgb_uint8.ndim != 3 or rgb_uint8.shape[-1] != 3:
            raise ValueError(
                f"Expected [H, W, 3] uint8 RGB, got shape={rgb_uint8.shape} dtype={rgb_uint8.dtype}"
            )
        return rgb_uint8
