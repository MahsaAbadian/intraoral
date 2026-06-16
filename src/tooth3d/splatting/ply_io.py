"""
3D Gaussian Splatting ``.ply`` reader / writer.

The on-disk layout matches the INRIA reference implementation (and is
the same format that SuperSplat, antimatter15/splat, mkkellogg's
GaussianSplats3D, and ``viser.GaussianSplats`` consume), so a
checkpoint produced by our trainer can be dragged into any web viewer.

Per-vertex fields, in order:
    x, y, z                                 (means)
    nx, ny, nz                              (zeros - placeholder normals)
    f_dc_0, f_dc_1, f_dc_2                  (SH DC, 3 channels)
    f_rest_0 ... f_rest_(3*K - 1)           (higher-order SH; channel-major)
    opacity                                  (logit space)
    scale_0, scale_1, scale_2                (log space)
    rot_0, rot_1, rot_2, rot_3               (quat wxyz, normalized)

All floats are little-endian 32-bit. Written via ``plyfile`` so we get
the right header automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class GaussianPLYRecord:
    """A loaded set of Gaussians, as written by :func:`write_gaussians_ply`."""

    means: np.ndarray            # [P, 3] float32
    quats: np.ndarray            # [P, 4] float32 (w, x, y, z)
    log_scales: np.ndarray       # [P, 3] float32
    opacities: np.ndarray        # [P]    float32 (logits)
    sh_dc: np.ndarray            # [P, 3] float32
    sh_rest: np.ndarray          # [P, K-1, 3] float32
    sh_degree: int

    @property
    def num_points(self) -> int:
        return int(self.means.shape[0])


def _check_shapes(
    means: np.ndarray,
    quats: np.ndarray,
    log_scales: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
) -> int:
    p = int(means.shape[0])
    if means.shape != (p, 3):
        raise ValueError(f"means must be [P, 3]; got {means.shape}")
    if quats.shape != (p, 4):
        raise ValueError(f"quats must be [P, 4]; got {quats.shape}")
    if log_scales.shape != (p, 3):
        raise ValueError(f"log_scales must be [P, 3]; got {log_scales.shape}")
    if opacities.shape != (p,):
        raise ValueError(f"opacities must be [P]; got {opacities.shape}")
    if sh_dc.shape != (p, 3):
        raise ValueError(f"sh_dc must be [P, 3]; got {sh_dc.shape}")
    if sh_rest.ndim != 3 or sh_rest.shape[0] != p or sh_rest.shape[2] != 3:
        raise ValueError(f"sh_rest must be [P, K-1, 3]; got {sh_rest.shape}")
    return p


def write_gaussians_ply(
    path: str | Path,
    means: np.ndarray,
    quats: np.ndarray,
    log_scales: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
) -> Path:
    """Write a Gaussian Splatting ``.ply``.

    All input arrays must already be in the right *storage* space (log
    scales, logit opacities, SH coefficients). See
    :class:`tooth3d.splatting.init.GaussianInitParams` for the
    canonical layout produced by our init helpers / trainer.
    """
    try:
        from plyfile import PlyData, PlyElement
    except ImportError as exc:
        raise RuntimeError(
            "plyfile is required to write 3DGS checkpoints.\n"
            "Install with:  pip install plyfile"
        ) from exc

    p = _check_shapes(means, quats, log_scales, opacities, sh_dc, sh_rest)

    k_rest = int(sh_rest.shape[1])
    f_rest_count = k_rest * 3

    dtype = (
        [("x", "f4"), ("y", "f4"), ("z", "f4")]
        + [("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
        + [(f"f_dc_{i}", "f4") for i in range(3)]
        + [(f"f_rest_{i}", "f4") for i in range(f_rest_count)]
        + [("opacity", "f4")]
        + [(f"scale_{i}", "f4") for i in range(3)]
        + [(f"rot_{i}", "f4") for i in range(4)]
    )

    elements = np.empty(p, dtype=dtype)
    elements["x"] = means[:, 0]
    elements["y"] = means[:, 1]
    elements["z"] = means[:, 2]
    elements["nx"] = 0.0
    elements["ny"] = 0.0
    elements["nz"] = 0.0
    for c in range(3):
        elements[f"f_dc_{c}"] = sh_dc[:, c]
    # 3DGS reference stores f_rest in channel-major order:
    #   index = channel * k_rest + sh_coeff_idx
    sh_rest_chan_major = sh_rest.transpose(0, 2, 1).reshape(p, f_rest_count)
    for i in range(f_rest_count):
        elements[f"f_rest_{i}"] = sh_rest_chan_major[:, i]
    elements["opacity"] = opacities
    for c in range(3):
        elements[f"scale_{c}"] = log_scales[:, c]
    for c in range(4):
        elements[f"rot_{c}"] = quats[:, c]

    el = PlyElement.describe(elements, "vertex")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([el]).write(str(out_path))
    return out_path


def read_gaussians_ply(path: str | Path) -> GaussianPLYRecord:
    """Read a 3DGS-format ``.ply`` written by :func:`write_gaussians_ply`."""
    try:
        from plyfile import PlyData
    except ImportError as exc:
        raise RuntimeError(
            "plyfile is required to read 3DGS checkpoints.\n"
            "Install with:  pip install plyfile"
        ) from exc

    ply = PlyData.read(str(path))
    if "vertex" not in [e.name for e in ply.elements]:
        raise ValueError(f"PLY at {path} is missing a 'vertex' element.")
    v = ply["vertex"].data
    p = int(v.shape[0])

    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    sh_dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], axis=1).astype(np.float32)

    f_rest_names = sorted(
        (name for name in v.dtype.names if name.startswith("f_rest_")),
        key=lambda n: int(n.split("_")[-1]),
    )
    f_rest_count = len(f_rest_names)
    if f_rest_count % 3 != 0:
        raise ValueError(
            f"f_rest count {f_rest_count} is not a multiple of 3 in {path}"
        )
    k_rest = f_rest_count // 3
    sh_degree = int(np.round(np.sqrt(k_rest + 1) - 1.0))

    if f_rest_count > 0:
        sh_rest_chan_major = np.stack([v[name] for name in f_rest_names], axis=1).astype(
            np.float32
        )
        sh_rest = sh_rest_chan_major.reshape(p, 3, k_rest).transpose(0, 2, 1)
    else:
        sh_rest = np.zeros((p, 0, 3), dtype=np.float32)

    opacities = np.asarray(v["opacity"], dtype=np.float32)
    log_scales = np.stack([v[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float32)
    quats = np.stack([v[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float32)

    return GaussianPLYRecord(
        means=means,
        quats=quats,
        log_scales=log_scales,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        sh_degree=sh_degree,
    )
