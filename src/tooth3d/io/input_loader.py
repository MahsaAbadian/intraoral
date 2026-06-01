from __future__ import annotations

import shutil
from pathlib import Path

import cv2


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() not in IMAGE_EXTENSIONS


def is_image_folder(path: Path) -> bool:
    return path.is_dir()


def _list_images_in_folder(folder: Path) -> list[Path]:
    images: list[Path] = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(p)
    return images


def _extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    frame_stride: int,
    max_frames: int,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    saved_paths: list[Path] = []
    idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_stride == 0:
            out_path = output_dir / f"frame_{saved:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_paths.append(out_path)
            saved += 1
            if saved >= max_frames:
                break
        idx += 1

    cap.release()
    return saved_paths


def _copy_images_from_folder(
    folder: Path,
    output_dir: Path,
    frame_stride: int,
    max_frames: int,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_images = _list_images_in_folder(folder)
    if not all_images:
        raise RuntimeError(f"No images found in folder: {folder}")

    sampled = all_images[::max(1, frame_stride)][:max_frames]

    saved_paths: list[Path] = []
    for i, src in enumerate(sampled):
        dst = output_dir / f"frame_{i:05d}{src.suffix.lower()}"
        if dst.resolve() != src.resolve():
            shutil.copy2(src, dst)
        saved_paths.append(dst)
    return saved_paths


def load_frames(
    input_path: str | Path,
    output_dir: str | Path,
    frame_stride: int = 1,
    max_frames: int = 9999,
) -> list[Path]:
    """
    Load frames from either a video file or a folder of images.

    Behavior:
    - If input_path is a directory: read all images in that folder (sorted), apply frame_stride
      sampling and max_frames cap, then copy them into output_dir as a unified frame set.
    - If input_path is a file (assumed video): decode frames with OpenCV, apply frame_stride
      and max_frames, and save JPGs into output_dir.

    Returns the list of frame paths in output_dir.
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if is_image_folder(input_path):
        return _copy_images_from_folder(
            folder=input_path,
            output_dir=output_dir,
            frame_stride=frame_stride,
            max_frames=max_frames,
        )

    if is_video_file(input_path):
        return _extract_frames_from_video(
            video_path=input_path,
            output_dir=output_dir,
            frame_stride=frame_stride,
            max_frames=max_frames,
        )

    raise ValueError(
        f"Unsupported input: {input_path}. "
        f"Provide a video file or a directory of images ({sorted(IMAGE_EXTENSIONS)})."
    )
