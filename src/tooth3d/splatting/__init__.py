"""
Per-patient 3D Gaussian Splatting fitting + viewer.

This package adds Track A's primary method to the pipeline:
    video / rendered frames -> per-patient 3DGS scene that renders novel
    views in real time.

The optimization loop is implemented on top of `gsplat`
(https://github.com/nerfstudio-project/gsplat) and is CUDA-only. The
viewer is a `viser` server (https://github.com/nerfstudio-project/viser).
All other modules in this package (config, dataset, init, ply_io,
metrics) are pure NumPy / PyTorch so they remain importable on Mac for
data prep and inspection without `gsplat` installed.
"""
from tooth3d.splatting.config import GsplatConfig, load_gsplat_config
from tooth3d.splatting.dataset import SplatScene
from tooth3d.splatting.init import (
    GaussianInitParams,
    init_from_points,
    random_in_bbox_points,
    sphere_points,
    vggt_unproject_points,
)
from tooth3d.splatting.ply_io import read_gaussians_ply, write_gaussians_ply

__all__ = [
    "GsplatConfig",
    "load_gsplat_config",
    "SplatScene",
    "GaussianInitParams",
    "init_from_points",
    "random_in_bbox_points",
    "sphere_points",
    "vggt_unproject_points",
    "read_gaussians_ply",
    "write_gaussians_ply",
]
