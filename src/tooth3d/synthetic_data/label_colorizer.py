"""
Per-vertex colorization for Teeth3DS scans.

Teeth3DS meshes ship without textures. To make the renders look at least
vaguely like real teeth we colorize each vertex from its FDI label:

    label == 0           -> gingiva   (pink, per-mesh hue jitter)
    label != 0 (any tooth) -> enamel  (off-white, per-tooth value jitter)

This is intentionally cartoon-y. The plan acknowledges a large sim-to-real
gap; a more realistic specular pass can be added later (e.g.
UnReflectAnything's Virtual Highlight Synthesis or a Cook-Torrance shader).
"""
from __future__ import annotations

import numpy as np


GINGIVA_LABEL = 0

_GINGIVA_BASE_RGB = np.array([220, 150, 150], dtype=np.float32)
_ENAMEL_BASE_RGB = np.array([235, 230, 215], dtype=np.float32)


def colorize_by_label(
    labels: np.ndarray,
    instances: np.ndarray | None = None,
    seed: int | None = None,
    enamel_value_jitter: float = 0.06,
    gingiva_hue_jitter: float = 0.04,
) -> np.ndarray:
    """
    Map per-vertex FDI labels to per-vertex RGB in [0, 1].

    Args:
        labels: ``[V]`` integer FDI labels (0 = gingiva).
        instances: ``[V]`` per-tooth instance ids. If given, every tooth
            instance gets its own constant value jitter (so neighboring teeth
            look slightly different brightness-wise).
        seed: RNG seed for the jitter draws. None -> stochastic.
        enamel_value_jitter: Max +/- multiplicative jitter applied per tooth.
        gingiva_hue_jitter: Max +/- additive jitter applied to gingiva RGB.

    Returns:
        ``[V, 3]`` float32 array in [0, 1].
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)

    colors = np.empty((labels.shape[0], 3), dtype=np.float32)

    gingiva_mask = labels == GINGIVA_LABEL
    if gingiva_mask.any():
        gingiva_color = _GINGIVA_BASE_RGB / 255.0
        jitter = rng.uniform(-gingiva_hue_jitter, gingiva_hue_jitter, size=3).astype(np.float32)
        colors[gingiva_mask] = np.clip(gingiva_color + jitter, 0.0, 1.0)

    tooth_mask = ~gingiva_mask
    if tooth_mask.any():
        enamel_color = _ENAMEL_BASE_RGB / 255.0
        if instances is None:
            jitter = rng.uniform(-enamel_value_jitter, enamel_value_jitter, size=int(tooth_mask.sum())).astype(np.float32)
            colors[tooth_mask] = np.clip(enamel_color[None, :] * (1.0 + jitter[:, None]), 0.0, 1.0)
        else:
            instances_arr = np.asarray(instances)
            unique_ids = np.unique(instances_arr[tooth_mask])
            per_id_jitter = {
                int(uid): float(rng.uniform(-enamel_value_jitter, enamel_value_jitter))
                for uid in unique_ids
            }
            jitter = np.array(
                [per_id_jitter[int(i)] for i in instances_arr[tooth_mask]],
                dtype=np.float32,
            )
            colors[tooth_mask] = np.clip(enamel_color[None, :] * (1.0 + jitter[:, None]), 0.0, 1.0)

    return colors
