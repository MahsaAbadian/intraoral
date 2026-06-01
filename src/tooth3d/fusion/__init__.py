"""3D reconstruction algorithms (model-agnostic).

- ``tsdf``: multi-view TSDF fusion of depth + camera poses. Best when poses
  are sub-voxel-accurate; recommended for DA3 after scale normalization.
- ``unproject``: multi-view depth unprojection + concatenation (HF-demo-style).
  Robust to small pose error, recommended for VGGT-Omega.
- ``single_frame``: depth-map unprojection + grid / poisson / ball-pivoting
  meshing from a single RGB + depth pair.
- ``legacy_tsdf``: V2-era RGBD odometry + TSDF, kept for the V2 pipeline.
"""
