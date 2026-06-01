from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from tooth3d.models.base import DepthModel, MultiViewPrediction, autodetect_device


_VGGT_OMEGA_INSTALL_HINT = (
    "VGGT-Omega is not installed in this venv.\n"
    "\n"
    "Install it into a Python 3.11+ venv:\n"
    "  python3.11 -m venv .venv-vggt\n"
    "  source .venv-vggt/bin/activate\n"
    "  pip install -r requirements.txt\n"
    "  pip install git+https://github.com/facebookresearch/vggt-omega.git\n"
    "\n"
    "Then point model.checkpoint in configs/vggt_omega.yaml at the LOCAL .pt\n"
    "file you downloaded (default: checkpoints/vggt_omega_1b_512.pt).\n"
)


def _squeeze_leading_batch(t):
    """Drop a leading batch dim of size 1 if present (`[1, N, ...]` -> `[N, ...]`)."""
    if t is None:
        return None
    if t.dim() >= 1 and t.shape[0] == 1:
        return t.squeeze(0)
    return t


class VGGTOmegaModel(DepthModel):
    """
    Adapter for Facebook Research's VGGT-Omega (CVPR 2026 Oral).

    VGGT-Omega is a feed-forward transformer that infers camera extrinsics,
    intrinsics, depth, and depth confidence in a single forward pass from
    one or many views. It's a natural multi-view successor to VGGT.

    Notes on configuration:
      - `checkpoint` MUST be a LOCAL path to a .pt file. Download from the
        (gated) Hugging Face repo: https://huggingface.co/facebook/VGGT-Omega
      - `image_resolution` should match the chosen checkpoint:
          * 512 for `vggt_omega_1b_512.pt`
          * 256 for `vggt_omega_1b_256_text.pt` (text-aligned)
      - `enable_alignment` must be True only with the text-aligned checkpoint.

    GPU usage:
      The reference release targets CUDA. CPU / MPS work for tiny batches
      but expect long inference times. `autodetect_device` picks the best
      available device.
    """

    def __init__(
        self,
        checkpoint: str,
        device: str = "auto",
        image_resolution: int = 512,
        enable_alignment: bool = False,
        load_mode: str = "balanced",
    ) -> None:
        try:
            from vggt_omega.models import VGGTOmega
            from vggt_omega.utils.load_fn import load_and_preprocess_images
            from vggt_omega.utils.pose_enc import encoding_to_camera
        except ImportError as exc:
            raise RuntimeError(_VGGT_OMEGA_INSTALL_HINT) from exc

        import torch

        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"VGGT-Omega checkpoint not found at: {ckpt_path}\n"
                "Set model.checkpoint in your YAML to a LOCAL .pt file downloaded "
                "from https://huggingface.co/facebook/VGGT-Omega"
            )
        if load_mode not in {"balanced", "max_size"}:
            raise ValueError(
                f"load_mode must be 'balanced' or 'max_size', got '{load_mode}'."
            )

        self._torch = torch
        self._load_and_preprocess_images = load_and_preprocess_images
        self._encoding_to_camera = encoding_to_camera
        self.device = autodetect_device(device)
        self.image_resolution = int(image_resolution)
        self.enable_alignment = bool(enable_alignment)
        self.load_mode = load_mode

        model = VGGTOmega(enable_alignment=enable_alignment) if enable_alignment else VGGTOmega()
        # Memory hygiene: torch.load+load_state_dict holds the state_dict in
        # CPU RAM (~4 GiB for vggt_omega_1b_512.pt) in addition to the model
        # itself. Drop the state_dict immediately after copying weights in, so
        # we don't carry duplicate copies into the .to(device) move.
        state_dict = torch.load(str(ckpt_path), map_location="cpu")
        model.load_state_dict(state_dict)
        del state_dict
        gc.collect()
        model.eval()
        self.model = model.to(self.device)
        del model
        gc.collect()
        self._clear_device_cache()

    def predict_depth(self, rgb: np.ndarray) -> np.ndarray:
        """
        Single-image relative depth, normalized to [0, 1] for V2-compatibility.

        For real 3D reconstruction prefer `predict_multiview` so we keep the
        metric depth + camera poses produced by VGGT-Omega.
        """
        prediction = self.predict_multiview([rgb])
        depth_np = prediction.depth[0].astype(np.float32)
        depth_np -= depth_np.min()
        denom = depth_np.max()
        if denom > 1e-8:
            depth_np /= denom
        return depth_np

    def predict_multiview(self, rgbs: list[np.ndarray]) -> MultiViewPrediction:
        """
        Run VGGT-Omega inference on a list of RGB frames.

        VGGT-Omega's `load_and_preprocess_images` reads images from disk, so we
        materialize the input arrays into a temp directory and feed paths to
        the model. The output is converted into the shared
        :class:`MultiViewPrediction` schema.
        """
        if len(rgbs) == 0:
            raise ValueError("predict_multiview requires at least one image")

        torch = self._torch

        with tempfile.TemporaryDirectory(prefix="vggt_omega_in_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            image_paths: list[str] = []
            for i, rgb in enumerate(rgbs):
                arr = np.asarray(rgb)
                if arr.ndim != 3 or arr.shape[2] != 3:
                    raise ValueError(
                        f"Expected HxWx3 RGB image, got shape {arr.shape} at index {i}"
                    )
                if arr.dtype != np.uint8:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                path = tmp_root / f"frame_{i:05d}.png"
                Image.fromarray(arr).save(str(path))
                image_paths.append(str(path))

            images = self._load_and_preprocess_images(
                image_paths,
                mode=self.load_mode,
                image_resolution=self.image_resolution,
            ).to(self.device)

            self._clear_device_cache()
            with torch.inference_mode():
                predictions = self.model(images)

            extrinsics_t, intrinsics_t = self._encoding_to_camera(
                predictions["pose_enc"],
                predictions["images"].shape[-2:],
            )

        depth_t = _squeeze_leading_batch(predictions["depth"])
        if depth_t.dim() == 4 and depth_t.shape[-1] == 1:
            depth_t = depth_t.squeeze(-1)
        depth_np = depth_t.detach().float().cpu().numpy().astype(np.float32)

        conf_np: np.ndarray | None = None
        conf_t = predictions.get("depth_conf")
        if conf_t is not None:
            conf_t = _squeeze_leading_batch(conf_t)
            if conf_t.dim() == 4 and conf_t.shape[-1] == 1:
                conf_t = conf_t.squeeze(-1)
            conf_np = conf_t.detach().float().cpu().numpy().astype(np.float32)

        extrinsics_t = _squeeze_leading_batch(extrinsics_t)
        extrinsics_np = extrinsics_t.detach().float().cpu().numpy().astype(np.float32)

        intrinsics_t = _squeeze_leading_batch(intrinsics_t)
        intrinsics_np = (
            intrinsics_t.detach().float().cpu().numpy().astype(np.float32)
            if intrinsics_t is not None
            else None
        )

        imgs_t = _squeeze_leading_batch(predictions["images"])
        imgs_t = imgs_t.detach().float().cpu()
        imgs_t = imgs_t.permute(0, 2, 3, 1).clamp(0, 1)
        processed_np = (imgs_t.numpy() * 255.0).astype(np.uint8)

        return MultiViewPrediction(
            depth=depth_np,
            conf=conf_np,
            intrinsics=intrinsics_np,
            extrinsics=extrinsics_np,
            processed_images=processed_np,
        )

    def _clear_device_cache(self) -> None:
        """Best-effort free of cached allocator blocks on the active device."""
        torch = self._torch
        if self.device == "mps":
            empty = getattr(getattr(torch, "mps", None), "empty_cache", None)
            if callable(empty):
                empty()
        elif self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
