"""
Synthetic-data utilities for fine-tuning depth models on intraoral renders.

Workflow:
    Teeth3DS meshes  (tooth3d.synthetic_data.teeth3ds)
        -> per-vertex colors  (tooth3d.synthetic_data.label_colorizer)
        -> camera trajectories  (tooth3d.synthetic_data.camera_trajectories)
        -> rendered (RGB, depth, K, E) tuples  (tooth3d.synthetic_data.synth_renderer)
        -> on-disk dataset  (tools/render_synthetic_dataset.py)
        -> torch Dataset  (tooth3d.synthetic_data.synthetic_dataset)
"""
