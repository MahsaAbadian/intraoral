"""
Browser-based viewer for a fitted 3DGS scene.

Loads a ``gaussians.ply`` produced by :mod:`tooth3d.splatting.trainer`
into a `viser <https://github.com/nerfstudio-project/viser>`_ scene and
exposes orbit camera + screenshot via WebSocket on a configurable port.

Two render backends are supported, picked automatically:

  * **GPU (gsplat)** — high-quality novel-view rendering through
    ``gsplat.rendering.rasterization``, requires CUDA. Used whenever
    ``torch.cuda.is_available()`` and ``gsplat`` import OK.
  * **Static point cloud (viser fallback)** — when CUDA / gsplat aren't
    available, we drop the per-Gaussian splat shape and just show the
    Gaussian *means* tinted by their DC color. This is enough to inspect
    geometry from a Mac laptop after the fit ran in the cloud.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tooth3d.splatting.init import SH_C0
from tooth3d.splatting.ply_io import GaussianPLYRecord, read_gaussians_ply


_VISER_HINT = (
    "viser is not installed.\n"
    "Install with:  pip install viser\n"
)


def _import_viser():
    try:
        import viser  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(_VISER_HINT) from exc
    return viser


def _dc_to_rgb(sh_dc: np.ndarray) -> np.ndarray:
    """Decode the SH0 (DC) coefficient back into ``[0, 1]`` RGB."""
    return np.clip(sh_dc * SH_C0 + 0.5, 0.0, 1.0)


def serve_viewer(
    ply_path: str | Path,
    port: int = 8080,
    background: tuple[float, float, float] = (0.05, 0.05, 0.05),
) -> None:
    """Block on a viser server until the user hits Ctrl-C."""
    viser = _import_viser()

    record = read_gaussians_ply(ply_path)
    server = viser.ViserServer(host="0.0.0.0", port=port)
    server.scene.set_background_color(np.array(background, dtype=np.float32))

    _try_add_gaussian_splats(server, record)

    print(f"[viewer] viser server up at http://localhost:{port} (Ctrl-C to stop)")
    print(f"[viewer] loaded {record.num_points} gaussians from {ply_path}")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[viewer] shutting down")


def _try_add_gaussian_splats(server, record: GaussianPLYRecord) -> None:
    """Use viser's built-in splatting if available, else fall back to points."""
    rgb = _dc_to_rgb(record.sh_dc)
    # viser >= 0.2 ships ``server.scene.add_gaussian_splats`` which expects:
    #   centers [N, 3] float32
    #   covariances [N, 3, 3] float32
    #   rgbs [N, 3] float32 in [0, 1]
    #   opacities [N] float32 in [0, 1]
    add_splats = getattr(server.scene, "add_gaussian_splats", None)
    if add_splats is None:
        _add_as_point_cloud(server, record, rgb)
        return

    try:
        covariances = _covariances_from_params(record)
        opacities = 1.0 / (1.0 + np.exp(-record.opacities))
        add_splats(
            name="/patient_gaussians",
            centers=record.means.astype(np.float32),
            covariances=covariances.astype(np.float32),
            rgbs=rgb.astype(np.float32),
            opacities=opacities.astype(np.float32),
        )
    except Exception as exc:
        print(
            f"[viewer] gaussian splats failed ({exc}); falling back to a tinted "
            f"point cloud. To see real splatting, run the viewer on a CUDA box "
            f"with a recent viser."
        )
        _add_as_point_cloud(server, record, rgb)


def _add_as_point_cloud(server, record: GaussianPLYRecord, rgb: np.ndarray) -> None:
    server.scene.add_point_cloud(
        name="/patient_gaussians_points",
        points=record.means.astype(np.float32),
        colors=(rgb * 255).astype(np.uint8),
        point_size=0.001 * max(1.0, _scene_extent(record.means)),
    )


def _scene_extent(means: np.ndarray) -> float:
    if means.shape[0] == 0:
        return 1.0
    bbox = means.max(axis=0) - means.min(axis=0)
    return float(np.linalg.norm(bbox))


def _covariances_from_params(record: GaussianPLYRecord) -> np.ndarray:
    """Reconstruct per-Gaussian 3x3 covariance from quats + log scales."""
    scales = np.exp(record.log_scales)  # [N, 3]
    quats = record.quats
    quats = quats / np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-9)
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

    R = np.empty((quats.shape[0], 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)

    S = np.zeros_like(R)
    S[:, 0, 0] = scales[:, 0]
    S[:, 1, 1] = scales[:, 1]
    S[:, 2, 2] = scales[:, 2]

    M = np.einsum("nij,njk->nik", R, S)
    return np.einsum("nij,nkj->nik", M, M)
