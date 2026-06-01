from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from tooth3d.models.base import DepthModel


def _to_depth_vis(depth: np.ndarray) -> np.ndarray:
    depth_u8 = (depth * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)


def run_depth_on_frames(
    frame_paths: list[Path],
    model: DepthModel,
    depth_dir: str | Path,
    vis_dir: str | Path,
) -> list[Path]:
    depth_dir = Path(depth_dir)
    vis_dir = Path(vis_dir)
    depth_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    depth_paths: list[Path] = []
    for frame_path in tqdm(frame_paths, desc="Depth inference"):
        bgr = cv2.imread(str(frame_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth = model.predict_depth(rgb)

        depth_path = depth_dir / f"{frame_path.stem}.npy"
        np.save(depth_path, depth.astype(np.float32))
        depth_paths.append(depth_path)

        vis = _to_depth_vis(depth)
        cv2.imwrite(str(vis_dir / f"{frame_path.stem}.png"), vis)

    return depth_paths

