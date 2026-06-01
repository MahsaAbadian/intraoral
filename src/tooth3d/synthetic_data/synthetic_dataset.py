"""
PyTorch ``Dataset`` over rendered Teeth3DS samples.

The dataset reads .npz files written by ``tools/render_synthetic_dataset.py``
and groups them by (patient_id, jaw) so we can sample ``num_views`` views of
the same scan per training item (needed for the DA3 multi-view head).

A single sample dict has:
    rgb:        [N, 3, H, W] float32 in [0, 1]
    depth_mm:   [N, H, W]    float32, 0 where background
    valid:      [N, H, W]    bool, True on foreground pixels
    K:          [N, 3, 3]    float32
    extrinsic:  [N, 3, 4]    float32 (world-to-camera, OpenCV)
    patient_id: str
    jaw:        str
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class _ScanGroup:
    patient_id: str
    jaw: str
    sample_paths: list[Path]


def _normalize_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    return np.transpose(rgb_u8.astype(np.float32) / 255.0, (2, 0, 1))


class SyntheticTeethDataset(Dataset):
    """
    Args:
        root: directory containing ``index.json`` and ``train|val|test`` subdirs
            (the output of ``tools/render_synthetic_dataset.py``).
        split: which split to read.
        num_views: how many views of the same scan to return per item.
        min_views: minimum available views per scan to include it.
        depth_scale: divide ``depth_mm`` by this before returning (default 1.0,
            so output stays in millimeters).
        random_views: if True, sample ``num_views`` random views per item; if
            False, take the first ``num_views`` in deterministic order.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        num_views: int = 2,
        min_views: int = 2,
        depth_scale: float = 1.0,
        random_views: bool = True,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.num_views = int(num_views)
        self.depth_scale = float(depth_scale)
        self.random_views = bool(random_views)

        index_path = self.root / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"No index.json under {self.root}. Run tools/render_synthetic_dataset.py first."
            )
        entries = json.loads(index_path.read_text())

        groups: dict[tuple[str, str], _ScanGroup] = {}
        for entry in entries:
            if entry.get("split") != split:
                continue
            key = (entry["patient_id"], entry["jaw"])
            if key not in groups:
                groups[key] = _ScanGroup(
                    patient_id=entry["patient_id"],
                    jaw=entry["jaw"],
                    sample_paths=[],
                )
            groups[key].sample_paths.append(self.root / entry["path"])

        self.groups: list[_ScanGroup] = [g for g in groups.values() if len(g.sample_paths) >= min_views]
        if not self.groups:
            raise RuntimeError(
                f"No scans with >= {min_views} views found in split '{split}' under {self.root}."
            )

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> dict:
        group = self.groups[idx]

        n_available = len(group.sample_paths)
        if self.random_views:
            picks = np.random.choice(n_available, size=self.num_views, replace=n_available < self.num_views)
        else:
            picks = np.arange(min(self.num_views, n_available))
            if picks.size < self.num_views:
                pad = np.repeat(picks[-1:], self.num_views - picks.size)
                picks = np.concatenate([picks, pad])

        rgbs, depths, Ks, Es = [], [], [], []
        for p_idx in picks:
            with np.load(group.sample_paths[int(p_idx)]) as data:
                rgbs.append(_normalize_rgb(data["rgb"]))
                depth = data["depth_mm"].astype(np.float32) / self.depth_scale
                depths.append(depth)
                Ks.append(data["K"].astype(np.float32))
                Es.append(data["extrinsic"].astype(np.float32))

        rgb = np.stack(rgbs, axis=0)
        depth = np.stack(depths, axis=0)
        valid = depth > 0.0
        K = np.stack(Ks, axis=0)
        E = np.stack(Es, axis=0)

        return {
            "rgb": torch.from_numpy(rgb),
            "depth_mm": torch.from_numpy(depth),
            "valid": torch.from_numpy(valid),
            "K": torch.from_numpy(K),
            "extrinsic": torch.from_numpy(E),
            "patient_id": group.patient_id,
            "jaw": group.jaw,
        }


def collate_multiview(batch: list[dict]) -> dict:
    """Stack a batch of multi-view samples into batched tensors.

    Output tensors are ``[B, N, ...]`` for image-shaped fields, plus the
    string-valued fields as plain Python lists.
    """
    out = {}
    for key in ("rgb", "depth_mm", "valid", "K", "extrinsic"):
        out[key] = torch.stack([item[key] for item in batch], dim=0)
    out["patient_id"] = [item["patient_id"] for item in batch]
    out["jaw"] = [item["jaw"] for item in batch]
    return out
