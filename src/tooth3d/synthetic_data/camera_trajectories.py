"""
Synthetic intraoral camera trajectory generator.

Produces plausible "looking into a mouth" camera poses for a Teeth3DS scan.
Each pose is (intrinsics K, extrinsic E), where E is world-to-camera in the
OpenCV convention (matches ``MultiViewPrediction.extrinsics``).

The poses are arranged on an arc around the arch centroid:
    - distance to centroid: 25-60 mm  (intraoral close-up range)
    - yaw  (around the vertical axis): -90 deg to +90 deg  (left-to-right sweep)
    - pitch: -30 deg to +30 deg
    - small roll jitter
    - field of view: 60-85 deg

Coordinate conventions (OpenCV / COLMAP):
    - x right, y down, z forward  (camera looks down +z)
    - world is whatever the scan ships in (Teeth3DS uses mm, no convention
      across patients), so we work in scan-local space.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CameraView:
    """One synthetic camera view."""

    K: np.ndarray  # [3, 3] intrinsics
    extrinsic: np.ndarray  # [3, 4] world-to-camera, OpenCV
    image_size: tuple[int, int]  # (H, W)

    @property
    def camera_origin_world(self) -> np.ndarray:
        R = self.extrinsic[:3, :3]
        t = self.extrinsic[:3, 3]
        return -R.T @ t


def _look_at_extrinsic(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """
    Build a world-to-camera (3, 4) matrix in OpenCV convention.

    OpenCV camera: x right, y down, z forward (looking down +z from the eye).
    """
    forward = target - eye
    forward = forward / (np.linalg.norm(forward) + 1e-9)

    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(forward, up)
    right = right / (np.linalg.norm(right) + 1e-9)

    cam_down = np.cross(forward, right)
    cam_down = cam_down / (np.linalg.norm(cam_down) + 1e-9)

    R_wc = np.stack([right, cam_down, forward], axis=0)
    t_wc = -R_wc @ eye

    extrinsic = np.zeros((3, 4), dtype=np.float32)
    extrinsic[:3, :3] = R_wc
    extrinsic[:3, 3] = t_wc
    return extrinsic


def _intrinsics_for_fov(fov_deg: float, height: int, width: int) -> np.ndarray:
    fov_rad = np.deg2rad(fov_deg)
    fx = 0.5 * width / np.tan(fov_rad / 2.0)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return K


def generate_intraoral_views(
    vertices: np.ndarray,
    num_views: int,
    image_size: tuple[int, int] = (518, 518),
    distance_range_mm: tuple[float, float] = (25.0, 60.0),
    yaw_range_deg: tuple[float, float] = (-90.0, 90.0),
    pitch_range_deg: tuple[float, float] = (-30.0, 30.0),
    roll_jitter_deg: float = 8.0,
    fov_range_deg: tuple[float, float] = (60.0, 85.0),
    seed: int | None = None,
) -> list[CameraView]:
    """
    Sample ``num_views`` plausible intraoral camera poses around ``vertices``.

    Each view looks at a small jittered target near the mesh centroid.
    Yaw values are spread roughly uniformly across the range (so we get
    coverage of the arch rather than a cluster).
    """
    rng = np.random.default_rng(seed)
    height, width = image_size

    centroid = vertices.mean(axis=0).astype(np.float64)
    extent = (vertices.max(axis=0) - vertices.min(axis=0)).astype(np.float64)
    arch_radius = float(np.linalg.norm(extent[[0, 2]]) * 0.5) or 1.0

    yaws = np.linspace(yaw_range_deg[0], yaw_range_deg[1], num_views) + rng.uniform(
        -3.0, 3.0, size=num_views
    )

    views: list[CameraView] = []
    for i in range(num_views):
        yaw = float(yaws[i])
        pitch = float(rng.uniform(*pitch_range_deg))
        roll = float(rng.uniform(-roll_jitter_deg, roll_jitter_deg))
        distance = float(rng.uniform(*distance_range_mm))
        fov = float(rng.uniform(*fov_range_deg))

        yaw_rad = np.deg2rad(yaw)
        pitch_rad = np.deg2rad(pitch)
        offset = np.array(
            [
                (arch_radius + distance) * np.sin(yaw_rad) * np.cos(pitch_rad),
                -(arch_radius + distance) * np.sin(pitch_rad),
                (arch_radius + distance) * np.cos(yaw_rad) * np.cos(pitch_rad),
            ],
            dtype=np.float64,
        )
        eye = centroid + offset
        target = centroid + rng.uniform(-2.0, 2.0, size=3)

        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if roll != 0.0:
            roll_rad = np.deg2rad(roll)
            forward = target - eye
            forward = forward / (np.linalg.norm(forward) + 1e-9)
            cos_r, sin_r = np.cos(roll_rad), np.sin(roll_rad)
            up_perp = up - np.dot(up, forward) * forward
            up_perp = up_perp / (np.linalg.norm(up_perp) + 1e-9)
            right_perp = np.cross(forward, up_perp)
            up = cos_r * up_perp + sin_r * right_perp

        extrinsic = _look_at_extrinsic(eye, target, up)
        K = _intrinsics_for_fov(fov, height, width)
        views.append(CameraView(K=K, extrinsic=extrinsic, image_size=image_size))

    return views


def generate_intraoral_trajectory(
    vertices: np.ndarray,
    num_views: int,
    image_size: tuple[int, int] = (518, 518),
    distance_mm: float = 40.0,
    yaw_range_deg: tuple[float, float] = (-80.0, 80.0),
    pitch_amplitude_deg: float = 10.0,
    pitch_cycles: float = 1.5,
    fov_deg: float = 70.0,
    jitter_seed: int | None = 0,
    distance_jitter_mm: float = 2.0,
    target_jitter_mm: float = 1.0,
) -> list[CameraView]:
    """
    A *smooth* yaw sweep that mimics a phone-style intraoral video.

    Unlike :func:`generate_intraoral_views`, which samples camera poses
    independently (great for training a multi-view depth model, but
    unrealistic for a 3DGS input video), this trajectory:

      * sweeps yaw linearly from ``yaw_range_deg[0]`` to ``yaw_range_deg[1]``,
      * adds a slow sinusoidal pitch wobble (``pitch_cycles`` over the sweep),
      * keeps a near-constant distance to the arch centroid,
      * applies tiny per-frame jitter to mimic a hand-held camera.

    All other conventions (OpenCV camera, mesh-unit world) match
    :func:`generate_intraoral_views`, so the GT (K, E) pairs returned
    here drop straight into ``IntraoralRenderer`` and ``SplatScene``.
    """
    rng = np.random.default_rng(jitter_seed)
    height, width = image_size

    centroid = vertices.mean(axis=0).astype(np.float64)
    extent = (vertices.max(axis=0) - vertices.min(axis=0)).astype(np.float64)
    arch_radius = float(np.linalg.norm(extent[[0, 2]]) * 0.5) or 1.0

    if num_views < 2:
        yaws = np.array([0.5 * sum(yaw_range_deg)], dtype=np.float64)
    else:
        yaws = np.linspace(yaw_range_deg[0], yaw_range_deg[1], num_views)
    phase = np.linspace(0.0, pitch_cycles * 2.0 * np.pi, num_views)
    pitches = pitch_amplitude_deg * np.sin(phase)

    K = _intrinsics_for_fov(fov_deg, height, width)

    views: list[CameraView] = []
    for i in range(num_views):
        yaw = float(yaws[i])
        pitch = float(pitches[i])
        distance = distance_mm + float(rng.uniform(-distance_jitter_mm, distance_jitter_mm))

        yaw_rad = np.deg2rad(yaw)
        pitch_rad = np.deg2rad(pitch)
        offset = np.array(
            [
                (arch_radius + distance) * np.sin(yaw_rad) * np.cos(pitch_rad),
                -(arch_radius + distance) * np.sin(pitch_rad),
                (arch_radius + distance) * np.cos(yaw_rad) * np.cos(pitch_rad),
            ],
            dtype=np.float64,
        )
        eye = centroid + offset
        target = centroid + rng.uniform(-target_jitter_mm, target_jitter_mm, size=3)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        extrinsic = _look_at_extrinsic(eye, target, up)
        views.append(CameraView(K=K.copy(), extrinsic=extrinsic, image_size=image_size))

    return views


def group_overlapping_pairs(
    views: list[CameraView],
    max_yaw_gap_deg: float = 25.0,
) -> list[tuple[int, int]]:
    """
    Return pairs of view indices whose camera origins are close enough that
    they likely share image content (useful for multi-view supervision).
    """
    origins = np.stack([v.camera_origin_world for v in views], axis=0)
    n = origins.shape[0]
    if n < 2:
        return []

    norms = np.linalg.norm(origins, axis=1, keepdims=True)
    norms = np.where(norms < 1e-6, 1.0, norms)
    dirs = origins / norms
    cos_thresh = float(np.cos(np.deg2rad(max_yaw_gap_deg)))

    pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if float(dirs[i] @ dirs[j]) >= cos_thresh:
                pairs.append((i, j))
    return pairs
