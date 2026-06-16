"""
``SplatScene`` dataclass + loaders for the per-patient 3DGS pipeline.

A ``SplatScene`` is just a list of (RGB, K, world-to-camera extrinsic)
triples in a uniform schema, with an optional pre-baked initial point
cloud. The trainer consumes it as-is; nothing here depends on ``gsplat``.

Three loaders are provided:

  * ``from_synthetic_render_dir``  — reads ``.npz`` files written by
    :mod:`tools.render_synthetic_dataset`. Use this for held-out
    Teeth3DS evaluation (Stages 1-2).
  * ``from_vggt_prediction``       — converts a
    :class:`tooth3d.models.base.MultiViewPrediction` plus its source
    RGBs into a scene. Use this when poses come from VGGT-Omega.
  * ``from_video_or_folder``       — frames only. Combine with
    :func:`run_vggt_for_scene` (in this module) to fill in poses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class SplatScene:
    """A uniform multi-view scene description for the gsplat trainer.

    Attributes:
        rgbs: ``[N, H, W, 3]`` uint8, all views at the same (H, W).
        Ks:   ``[N, 3, 3]`` float32, pixel-space intrinsics.
        extrinsics: ``[N, 3, 4]`` float32, world-to-camera in OpenCV
            convention (x right, y down, z forward).
        init_xyz: optional ``[P, 3]`` float32 initial Gaussian means in
            world coordinates. If ``None``, the init step in
            :mod:`tooth3d.splatting.init` will produce them.
        init_rgb: optional ``[P, 3]`` float32 initial RGB colors in
            ``[0, 1]``, paired with ``init_xyz``.
        scene_scale: a single float used to scale per-parameter learning
            rates. Defaults to half the bounding-box diagonal so the
            rates work out of the box regardless of whether the scene is
            in millimeters or meters.
        metadata: free-form dict (patient_id, jaw, source path, ...).
    """

    rgbs: np.ndarray
    Ks: np.ndarray
    extrinsics: np.ndarray
    init_xyz: np.ndarray | None = None
    init_rgb: np.ndarray | None = None
    scene_scale: float = 1.0
    metadata: dict = field(default_factory=dict)

    @property
    def num_views(self) -> int:
        return int(self.rgbs.shape[0])

    @property
    def image_size(self) -> tuple[int, int]:
        return int(self.rgbs.shape[1]), int(self.rgbs.shape[2])

    def split_holdout(
        self, holdout_fraction: float, seed: int = 0
    ) -> tuple["SplatScene", "SplatScene"]:
        """Return ``(train_scene, holdout_scene)``.

        ``holdout_fraction == 0`` short-circuits to ``(self, empty)``.
        """
        n = self.num_views
        if holdout_fraction <= 0.0 or n < 4:
            empty = self._empty_clone()
            return self, empty

        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        n_holdout = max(1, int(round(n * holdout_fraction)))
        n_holdout = min(n_holdout, n - 1)
        holdout_idx = np.sort(order[:n_holdout])
        train_idx = np.sort(order[n_holdout:])
        return self._subview(train_idx), self._subview(holdout_idx)

    def _subview(self, idx: np.ndarray) -> "SplatScene":
        return SplatScene(
            rgbs=self.rgbs[idx],
            Ks=self.Ks[idx],
            extrinsics=self.extrinsics[idx],
            init_xyz=self.init_xyz,
            init_rgb=self.init_rgb,
            scene_scale=self.scene_scale,
            metadata={**self.metadata, "subview": True},
        )

    def _empty_clone(self) -> "SplatScene":
        h, w = self.image_size
        return SplatScene(
            rgbs=np.zeros((0, h, w, 3), dtype=np.uint8),
            Ks=np.zeros((0, 3, 3), dtype=np.float32),
            extrinsics=np.zeros((0, 3, 4), dtype=np.float32),
            init_xyz=self.init_xyz,
            init_rgb=self.init_rgb,
            scene_scale=self.scene_scale,
            metadata={**self.metadata, "subview": True, "empty": True},
        )


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def _camera_origins(extrinsics: np.ndarray) -> np.ndarray:
    """Convert ``[N, 3, 4]`` world-to-camera extrinsics to world-space origins."""
    R = extrinsics[:, :3, :3]
    t = extrinsics[:, :3, 3]
    return np.einsum("nij,nj->ni", np.transpose(R, (0, 2, 1)), -t)


def _scene_scale_from_cameras(
    extrinsics: np.ndarray, fallback: float = 1.0
) -> float:
    """Half the diagonal of the camera-origin bounding box; floor at ``fallback``."""
    if extrinsics.shape[0] == 0:
        return fallback
    origins = _camera_origins(extrinsics)
    if origins.shape[0] < 2:
        norm = float(np.linalg.norm(origins[0]))
        return max(norm, fallback)
    extent = origins.max(axis=0) - origins.min(axis=0)
    diag = float(np.linalg.norm(extent))
    return max(diag * 0.5, fallback)


def from_synthetic_render_dir(
    root: str | Path,
    patient_id: str = "",
    jaw: str = "",
    max_views: int | None = None,
) -> SplatScene:
    """
    Load all ``{patient}_{jaw}_*.npz`` files written by
    :mod:`tools.render_synthetic_dataset` from a single folder.

    The folder layout we expect is a flat directory of ``.npz`` files,
    one per rendered view. If ``patient_id`` / ``jaw`` are blank we
    pick the lexicographically first ``(patient, jaw)`` pair found.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Synthetic render dir not found: {root}")

    npz_files = sorted(p for p in root.iterdir() if p.suffix == ".npz")
    if not npz_files:
        raise FileNotFoundError(
            f"No .npz files under {root}. Run tools/render_synthetic_dataset.py first."
        )

    by_key: dict[tuple[str, str], list[Path]] = {}
    for p in npz_files:
        # Format: <patient>_<jaw>_<view>.npz. The patient id can itself
        # contain underscores in principle, so we cheat by reading the .npz.
        with np.load(p) as data:
            pid = bytes(data["patient_id"]).decode("utf-8") if "patient_id" in data else p.stem.split("_")[0]
            jw = bytes(data["jaw"]).decode("utf-8") if "jaw" in data else p.stem.split("_")[-2]
        by_key.setdefault((pid, jw), []).append(p)

    if patient_id and jaw:
        key = (patient_id, jaw)
        if key not in by_key:
            raise KeyError(
                f"(patient={patient_id}, jaw={jaw}) not found under {root}. "
                f"Available: {sorted(by_key)[:5]}..."
            )
    elif patient_id:
        candidates = [k for k in by_key if k[0] == patient_id]
        if not candidates:
            raise KeyError(f"patient {patient_id!r} not found under {root}")
        key = sorted(candidates)[0]
    else:
        key = sorted(by_key)[0]

    sample_paths = sorted(by_key[key])
    if max_views is not None and len(sample_paths) > max_views:
        step = max(1, len(sample_paths) // max_views)
        sample_paths = sample_paths[::step][:max_views]

    rgbs: list[np.ndarray] = []
    Ks: list[np.ndarray] = []
    Es: list[np.ndarray] = []
    for p in sample_paths:
        with np.load(p) as data:
            rgbs.append(data["rgb"].astype(np.uint8))
            Ks.append(data["K"].astype(np.float32))
            Es.append(data["extrinsic"].astype(np.float32))

    if not rgbs:
        raise RuntimeError(f"No usable views found for key {key} under {root}")

    rgbs_arr = np.stack(rgbs, axis=0)
    Ks_arr = np.stack(Ks, axis=0)
    Es_arr = np.stack(Es, axis=0)
    scale = _scene_scale_from_cameras(Es_arr, fallback=1.0)
    return SplatScene(
        rgbs=rgbs_arr,
        Ks=Ks_arr,
        extrinsics=Es_arr,
        scene_scale=scale,
        metadata={"patient_id": key[0], "jaw": key[1], "source": str(root)},
    )


def from_vggt_prediction(
    prediction,  # tooth3d.models.base.MultiViewPrediction
    source_rgbs: Iterable[np.ndarray] | None = None,
) -> SplatScene:
    """
    Convert a :class:`MultiViewPrediction` + the originating RGBs into a
    :class:`SplatScene`.

    We prefer ``prediction.processed_images`` because that's the exact
    pixel grid the predicted (K, E, depth) are aligned to. If those
    aren't usable we fall back to resizing ``source_rgbs`` to the
    predicted depth's spatial extent.
    """
    depth = np.asarray(prediction.depth)
    if depth.ndim != 3:
        raise ValueError(f"Expected prediction.depth of shape [N, H, W], got {depth.shape}")

    n, h, w = depth.shape

    processed = getattr(prediction, "processed_images", None)
    if processed is not None and processed.shape[0] == n and processed.shape[1:3] == (h, w):
        rgbs_arr = np.asarray(processed).astype(np.uint8)
    elif source_rgbs is not None:
        resized = []
        for rgb in source_rgbs:
            rgb_np = np.asarray(rgb)
            if rgb_np.shape[:2] != (h, w):
                rgb_np = cv2.resize(rgb_np, (w, h), interpolation=cv2.INTER_AREA)
            resized.append(rgb_np.astype(np.uint8))
        if len(resized) != n:
            raise ValueError(
                f"source_rgbs has {len(resized)} frames but prediction has {n}"
            )
        rgbs_arr = np.stack(resized, axis=0)
    else:
        raise ValueError(
            "VGGT prediction has no processed_images and no source_rgbs were provided."
        )

    if prediction.extrinsics is None:
        raise ValueError(
            "VGGT prediction is missing extrinsics; can't build a SplatScene."
        )
    Es_arr = np.asarray(prediction.extrinsics).astype(np.float32)
    if Es_arr.shape[1:] == (4, 4):
        Es_arr = Es_arr[:, :3, :]

    if prediction.intrinsics is not None:
        Ks_arr = np.asarray(prediction.intrinsics).astype(np.float32)
    else:
        # Fall back to a 70-deg FoV pinhole; matches the rest of the pipeline.
        fov_deg = 70.0
        fx = 0.5 * w / np.tan(np.deg2rad(fov_deg) / 2.0)
        K = np.array(
            [[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1]], dtype=np.float32
        )
        Ks_arr = np.broadcast_to(K, (n, 3, 3)).copy()

    scale = _scene_scale_from_cameras(Es_arr, fallback=1.0)
    return SplatScene(
        rgbs=rgbs_arr,
        Ks=Ks_arr,
        extrinsics=Es_arr,
        scene_scale=scale,
        metadata={"source": "vggt_omega"},
    )


def from_video_or_folder(
    path: str | Path,
    work_dir: str | Path,
    frame_stride: int = 1,
    max_frames: int = 220,
) -> list[Path]:
    """Thin wrapper over :func:`tooth3d.io.input_loader.load_frames`.

    Returns the list of frame file paths. Used as the front end for the
    Stage 3 "real video" case; poses then come from VGGT-Omega.
    """
    from tooth3d.io.input_loader import load_frames

    return load_frames(
        input_path=path,
        output_dir=Path(work_dir),
        frame_stride=frame_stride,
        max_frames=max_frames,
    )


def load_rgbs(frame_paths: Iterable[Path]) -> list[np.ndarray]:
    """Decode a list of image paths into RGB ``uint8`` arrays."""
    rgbs: list[np.ndarray] = []
    for fp in frame_paths:
        bgr = cv2.imread(str(fp))
        if bgr is None:
            continue
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not rgbs:
        raise RuntimeError("Could not decode any frames.")
    return rgbs
