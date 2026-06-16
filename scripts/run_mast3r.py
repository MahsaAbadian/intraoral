"""
Multi-view 3D reconstruction CLI using MASt3R.

Runs the full MASt3R SfM pipeline (pairwise inference → sparse global
alignment → dense point extraction) on a folder of images and saves the
result as a coloured PLY point cloud.

Usage
-----
    source .venv/bin/activate
    python scripts/run_mast3r.py run --config configs/mast3r_mouth.yaml

Outputs
-------
    outputs/mast3r_mouth/
        teeth_points.ply        coloured point cloud
        teeth_mesh.ply          triangulated mesh (smoother; use --mode mesh in viewer)
        camera_poses.json       per-image cam-to-world 4×4 matrices + focals
        cache/                  intermediate MASt3R forward-pass cache
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer
import yaml

# ── resolve repo root and add MASt3R / DUSt3R to sys.path ────────────────────
ROOT = Path(__file__).resolve().parents[1]
MAST3R = ROOT / "third_party" / "mast3r"
DUST3R = MAST3R / "dust3r"

for p in (str(MAST3R), str(DUST3R)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mast3r.utils.path_to_dust3r  # noqa: E402  (must follow sys.path setup)
from dust3r.utils.device import to_numpy  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment  # noqa: E402
from mast3r.image_pairs import make_pairs  # noqa: E402
from mast3r.model import AsymmetricMASt3R  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = str(ROOT / "configs" / "mast3r_mouth.yaml")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _resolve_device(device_str: str) -> str:
    if device_str == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_str


def _glob_images(image_dir: Path) -> list[str]:
    paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    return [str(p) for p in paths]


def _save_ply(path: Path, pts: np.ndarray, colors: np.ndarray) -> None:
    """Write a coloured point cloud as ASCII PLY (Open3D-compatible)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pts)
    # Clamp colours to [0, 255] uint8
    if colors.dtype != np.uint8:
        colors = np.clip(colors * 255, 0, 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write(
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        for (x, y, z), (r, g, b) in zip(pts.tolist(), colors.tolist()):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")
    typer.echo(f"Saved {n:,} points → {path}")


def _statistical_outlier_removal(
    pts: np.ndarray,
    nb_neighbors: int,
    std_ratio: float,
) -> np.ndarray:
    """Boolean keep-mask removing points far from their local neighbourhood.

    Mirrors Open3D's ``remove_statistical_outlier``: for each point, compute the
    mean distance to its ``nb_neighbors`` nearest neighbours, then drop points
    whose mean distance exceeds ``global_mean + std_ratio * global_std``. This is
    what kills the floating "porcupine" streaks MASt3R smears along view rays.
    """
    from scipy.spatial import cKDTree

    n = len(pts)
    if n <= nb_neighbors or nb_neighbors <= 0:
        return np.ones(n, dtype=bool)
    tree = cKDTree(pts)
    # +1 because the nearest neighbour of a point is itself (distance 0)
    dists, _ = tree.query(pts, k=nb_neighbors + 1, workers=-1)
    mean_dists = dists[:, 1:].mean(axis=1)
    thr = mean_dists.mean() + std_ratio * mean_dists.std()
    return mean_dists <= thr


def _radius_outlier_removal(
    pts: np.ndarray,
    radius: float,
    min_neighbors: int,
) -> np.ndarray:
    """Boolean keep-mask dropping points with too few neighbours within ``radius``.

    Removes sparse isolated floaters that statistical removal can miss when they
    cluster into thin streaks. Disabled when ``radius`` <= 0.
    """
    from scipy.spatial import cKDTree

    n = len(pts)
    if radius <= 0 or min_neighbors <= 0 or n == 0:
        return np.ones(n, dtype=bool)
    tree = cKDTree(pts)
    counts = tree.query_ball_point(pts, r=radius, workers=-1, return_length=True)
    # subtract 1 so a point does not count itself as a neighbour
    return (counts - 1) >= min_neighbors


def _filter_long_edges(mesh, max_edge_length: float):
    """Remove faces with any edge longer than max_edge_length (depth-discontinuity spikes)."""
    import trimesh

    if max_edge_length <= 0 or len(mesh.faces) == 0:
        return mesh
    v0 = mesh.vertices[mesh.faces[:, 0]]
    v1 = mesh.vertices[mesh.faces[:, 1]]
    v2 = mesh.vertices[mesh.faces[:, 2]]
    keep = (
        (np.linalg.norm(v0 - v1, axis=1) <= max_edge_length)
        & (np.linalg.norm(v1 - v2, axis=1) <= max_edge_length)
        & (np.linalg.norm(v2 - v0, axis=1) <= max_edge_length)
    )
    colors = mesh.visual.face_colors[keep] if mesh.visual.face_colors is not None else None
    return trimesh.Trimesh(
        vertices=mesh.vertices, faces=mesh.faces[keep], face_colors=colors, process=False
    )


def _save_mesh_ply(
    path: Path,
    imgs: list[np.ndarray],
    pts3d_list: list[np.ndarray],
    masks: list[np.ndarray],
    max_edge_length: float,
) -> None:
    """Export per-view depth sheets as a single triangulated mesh (MASt3R demo style)."""
    import trimesh
    from dust3r.viz import cat_meshes, pts3d_to_trimesh

    meshes = []
    for img, pts, msk in zip(imgs, pts3d_list, masks):
        h, w = img.shape[:2]
        pts3d_i = pts.reshape(h, w, 3)
        msk_i = msk.reshape(h, w) if msk.ndim == 1 else msk
        dist = np.linalg.norm(pts3d_i, axis=-1)
        msk_i = msk_i & np.isfinite(pts3d_i).all(axis=-1) & (dist > 0.05)
        meshes.append(pts3d_to_trimesh(img, pts3d_i, msk_i))

    combined = trimesh.Trimesh(**cat_meshes(meshes))
    n_faces_before = len(combined.faces)
    combined = _filter_long_edges(combined, max_edge_length)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.export(str(path))
    typer.echo(
        f"Saved mesh ({len(combined.vertices):,} verts, {len(combined.faces):,} faces, "
        f"dropped {n_faces_before - len(combined.faces):,} long-edge faces) → {path}"
    )


def _save_poses(path: Path, scene, img_paths: list[str]) -> None:
    """Save camera poses and focal lengths to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cam2world = to_numpy(scene.get_im_poses())   # [N, 4, 4]
    focals = to_numpy(scene.get_focals())         # [N]
    poses = []
    for i, img_path in enumerate(img_paths):
        poses.append({
            "image": img_path,
            "focal_px": float(focals[i]),
            "cam2world": cam2world[i].tolist(),
        })
    with open(path, "w") as f:
        json.dump(poses, f, indent=2)
    typer.echo(f"Saved {len(poses)} camera poses → {path}")


# ── core pipeline ─────────────────────────────────────────────────────────────

def run_mast3r_pipeline(
    config_path: str,
    max_images: int,
    min_conf_thr: float | None,
    niter1: int | None,
    niter2: int | None,
) -> None:
    cfg = _load_config(config_path)

    # Config knobs (CLI overrides take precedence when not None / 0)
    image_dir = ROOT / cfg["image_dir"]
    output_dir = ROOT / cfg["output_dir"]
    model_name: str = cfg["model_name"]
    device = _resolve_device(cfg.get("device", "auto"))
    image_size: int = cfg.get("image_size", 512)
    scene_graph: str = cfg.get("scene_graph", "complete")
    _lr1: float = cfg.get("lr1", 0.07)
    _niter1: int = niter1 if niter1 else cfg.get("niter1", 300)
    _lr2: float = cfg.get("lr2", 0.01)
    _niter2: int = niter2 if niter2 else cfg.get("niter2", 300)
    opt_depth: bool = cfg.get("opt_depth", True)
    shared_intrinsics: bool = cfg.get("shared_intrinsics", False)
    matching_conf_thr: float = cfg.get("matching_conf_thr", 0.0)
    _min_conf_thr: float = min_conf_thr if min_conf_thr is not None else cfg.get("min_conf_thr", 1.5)
    _min_conf_thr_mesh: float = float(cfg.get("min_conf_thr_mesh", 1.0))
    max_edge_length: float = float(cfg.get("max_edge_length_m", 0.03))
    clean_depth: bool = cfg.get("clean_depth", True)
    subsample: int = int(cfg.get("subsample", 2))
    export_mesh: bool = bool(cfg.get("export_mesh", True))

    # Spatial outlier removal — strips the floating "porcupine" streaks that the
    # confidence threshold alone cannot catch.
    outlier_removal: bool = bool(cfg.get("outlier_removal", True))
    sor_nb_neighbors: int = int(cfg.get("sor_nb_neighbors", 20))
    sor_std_ratio: float = float(cfg.get("sor_std_ratio", 2.0))
    ror_radius_m: float = float(cfg.get("ror_radius_m", 0.0))
    ror_min_neighbors: int = int(cfg.get("ror_min_neighbors", 8))

    typer.echo(f"Device: {device}")
    typer.echo(f"Image dir: {image_dir}")
    typer.echo(f"Output dir: {output_dir}")

    # ── 1. Collect images ────────────────────────────────────────────────────
    all_paths = _glob_images(image_dir)
    if max_images and len(all_paths) > max_images:
        step = len(all_paths) // max_images
        all_paths = all_paths[::step][:max_images]
    typer.echo(f"Images: {len(all_paths)}")

    # ── 2. Load model ────────────────────────────────────────────────────────
    typer.echo(f"Loading model: {model_name}")
    model = AsymmetricMASt3R.from_pretrained(model_name).to(device)
    model.eval()

    # ── 3. Load & pair images ────────────────────────────────────────────────
    typer.echo("Loading images …")
    imgs = load_images(all_paths, size=image_size, verbose=False)
    pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True)
    typer.echo(f"Image pairs: {len(pairs)}")

    # ── 4. Sparse global alignment ───────────────────────────────────────────
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(
        f"Running sparse_global_alignment  "
        f"(coarse: lr={_lr1}, niter={_niter1}  |  fine: lr={_lr2}, niter={_niter2})"
    )
    scene = sparse_global_alignment(
        all_paths, pairs, str(cache_dir), model,
        lr1=_lr1, niter1=_niter1,
        lr2=_lr2, niter2=_niter2,
        device=device,
        opt_depth=opt_depth,
        shared_intrinsics=shared_intrinsics,
        matching_conf_thr=matching_conf_thr,
        subsample=subsample,
    )

    # ── 5. Extract dense point cloud ─────────────────────────────────────────
    typer.echo(f"Extracting dense geometry (subsample={subsample}) …")
    pts3d_list, _, confs_list = to_numpy(
        scene.get_dense_pts3d(clean_depth=clean_depth, subsample=subsample)
    )
    rgbs = scene.imgs  # list of [H, W, 3] float32 in [0, 1]

    all_confs = np.concatenate([c.ravel() for c in confs_list])
    total_dense = len(all_confs)
    kept = int((all_confs > _min_conf_thr).sum())
    pct = 100.0 * kept / total_dense if total_dense else 0.0
    pcts = np.percentile(all_confs, [10, 25, 50, 75, 90])
    typer.echo(
        f"Confidence stats (clean_depth={clean_depth}): "
        f"p10={pcts[0]:.3f} p25={pcts[1]:.3f} p50={pcts[2]:.3f} "
        f"p75={pcts[3]:.3f} p90={pcts[4]:.3f}"
    )
    typer.echo(
        f"Keeping {kept:,} / {total_dense:,} dense points "
        f"({pct:.1f}%) at min_conf_thr={_min_conf_thr}"
    )
    if kept < 0.01 * total_dense:
        typer.echo(
            "WARNING: fewer than 1% of points kept — try lowering min_conf_thr "
            "(e.g. 0.3–0.5 for intraoral) or set clean_depth: false in the YAML."
        )

    masks = [c > _min_conf_thr for c in confs_list]
    mesh_masks = [c > _min_conf_thr_mesh for c in confs_list]

    pts_parts, col_parts = [], []
    for pts, col, msk in zip(pts3d_list, rgbs, masks):
        flat_msk = msk.ravel()
        pts_parts.append(pts.reshape(-1, 3)[flat_msk])
        col_parts.append(col.reshape(-1, 3)[flat_msk])

    pts_all = np.concatenate(pts_parts, axis=0)
    col_all = np.concatenate(col_parts, axis=0)

    # Drop non-finite points
    valid = np.isfinite(pts_all).all(axis=1)
    pts_all = pts_all[valid]
    col_all = col_all[valid]
    typer.echo(f"Valid points after finite check: {len(pts_all):,}")

    # ── 5b. Spatial outlier removal (kills floating streaks) ─────────────────
    if outlier_removal and len(pts_all):
        n_before = len(pts_all)
        keep = _statistical_outlier_removal(pts_all, sor_nb_neighbors, sor_std_ratio)
        pts_all, col_all = pts_all[keep], col_all[keep]
        typer.echo(
            f"Statistical outlier removal (k={sor_nb_neighbors}, "
            f"std_ratio={sor_std_ratio}): kept {len(pts_all):,} / {n_before:,} "
            f"(dropped {n_before - len(pts_all):,})"
        )
        if ror_radius_m > 0 and len(pts_all):
            n_before = len(pts_all)
            keep = _radius_outlier_removal(pts_all, ror_radius_m, ror_min_neighbors)
            pts_all, col_all = pts_all[keep], col_all[keep]
            typer.echo(
                f"Radius outlier removal (r={ror_radius_m}m, "
                f"min_neighbors={ror_min_neighbors}): kept {len(pts_all):,} / "
                f"{n_before:,} (dropped {n_before - len(pts_all):,})"
            )

    # ── 6. Save outputs ──────────────────────────────────────────────────────
    _save_ply(output_dir / "teeth_points.ply", pts_all, col_all)
    if export_mesh:
        typer.echo(
            f"Building mesh (min_conf_thr_mesh={_min_conf_thr_mesh}, "
            f"max_edge_length_m={max_edge_length}) …"
        )
        _save_mesh_ply(
            output_dir / "teeth_mesh.ply",
            rgbs, pts3d_list, mesh_masks, max_edge_length,
        )
    _save_poses(output_dir / "camera_poses.json", scene, all_paths)
    typer.echo("Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _run(
    config_path: str,
    max_images: int,
    min_conf_thr: float | None,
    niter1: int | None,
    niter2: int | None,
) -> None:
    try:
        run_mast3r_pipeline(config_path, max_images, min_conf_thr, niter1, niter2)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Annotated[str, typer.Option("--config", help="Path to YAML config.")] = DEFAULT_CONFIG,
    max_images: Annotated[int, typer.Option("--max-images", help="Cap on number of input images (0 = no limit).")] = 0,
    min_conf_thr: Annotated[float | None, typer.Option("--min-conf-thr", help="Point confidence threshold. Overrides YAML.")] = None,
    niter1: Annotated[int | None, typer.Option("--niter1", help="Coarse alignment iterations. Overrides YAML.")] = None,
    niter2: Annotated[int | None, typer.Option("--niter2", help="Fine alignment iterations. Overrides YAML.")] = None,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(config, max_images, min_conf_thr, niter1, niter2)


@app.command("run")
def run_command(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    max_images: Annotated[int, typer.Option("--max-images")] = 0,
    min_conf_thr: Annotated[float | None, typer.Option("--min-conf-thr")] = None,
    niter1: Annotated[int | None, typer.Option("--niter1")] = None,
    niter2: Annotated[int | None, typer.Option("--niter2")] = None,
) -> None:
    _run(config, max_images, min_conf_thr, niter1, niter2)


if __name__ == "__main__":
    app()
