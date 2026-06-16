"""Camera intrinsics helpers (EXIF / phone focal length → pixel K)."""

from __future__ import annotations

import numpy as np


def focal_pixels_from_35mm_equiv(focal_35mm: float, width: int, height: int) -> float:
    """Convert 35 mm equivalent focal length to pixels (fx ≈ fy)."""
    return (float(focal_35mm) / 36.0) * max(int(width), int(height))


def focal_pixels_from_physical(
    focal_mm: float, sensor_width_mm: float, width: int, height: int
) -> float:
    """Convert physical focal length (mm) and sensor width to pixels."""
    return (float(focal_mm) / float(sensor_width_mm)) * max(int(width), int(height))


def resolve_focal_pixels(
    width: int,
    height: int,
    *,
    focal_length_px: float | None = None,
    focal_length_35mm: float | None = None,
    focal_length_mm: float | None = None,
    sensor_width_mm: float | None = None,
) -> float:
    """Pick focal length in pixels from the first configured source."""
    if focal_length_px is not None:
        return float(focal_length_px)
    if focal_length_35mm is not None:
        return focal_pixels_from_35mm_equiv(focal_length_35mm, width, height)
    if focal_length_mm is not None and sensor_width_mm is not None:
        return focal_pixels_from_physical(
            focal_length_mm, sensor_width_mm, width, height
        )
    raise ValueError(
        "Need one of: focal_length_px, focal_length_35mm, or "
        "(focal_length_mm + sensor_width_mm)."
    )


def pinhole_intrinsics(
    width: int,
    height: int,
    *,
    focal_length_px: float | None = None,
    focal_length_35mm: float | None = None,
    focal_length_mm: float | None = None,
    sensor_width_mm: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
) -> np.ndarray:
    """Build a 3×3 OpenCV-style K for the given image size."""
    w, h = int(width), int(height)
    f = resolve_focal_pixels(
        w,
        h,
        focal_length_px=focal_length_px,
        focal_length_35mm=focal_length_35mm,
        focal_length_mm=focal_length_mm,
        sensor_width_mm=sensor_width_mm,
    )
    K = np.eye(3, dtype=np.float32)
    K[0, 0] = K[1, 1] = f
    K[0, 2] = w / 2.0 if cx is None else float(cx)
    K[1, 2] = h / 2.0 if cy is None else float(cy)
    return K


def average_focal_from_intrinsics(K: np.ndarray) -> float:
    """Mean of fx and fy (DA3 metric scaling convention)."""
    return (float(K[0, 0]) + float(K[1, 1])) / 2.0


def apply_da3_metric_depth_scale(
    depth: np.ndarray, focal_px: float, divisor: float = 300.0
) -> np.ndarray:
    """``metric_depth = focal_px * net_output / divisor`` (DA3METRIC-LARGE)."""
    return depth.astype(np.float32) * (float(focal_px) / float(divisor))
