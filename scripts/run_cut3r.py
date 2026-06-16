"""
Online dense 3D reconstruction CLI using CUT3R.

CUT3R (Continuous Updating Transformer for 3D Reconstruction, CVPR 2025 Oral)
is a stateful recurrent model: it ingests a stream of frames and, for each one,
regresses a metric-scale per-pixel pointmap plus camera intrinsics/extrinsics in
a shared world coordinate frame. This script runs that feed-forward pass headless
(no viser viewer) on a video or image folder and saves the fused result as a
coloured PLY point cloud plus per-frame camera poses.

Optionally, DUSt3R-style global alignment (``global_alignment: true`` or
``--ga``) jointly refines per-frame depth, poses and intrinsics so the fused
pointmaps agree — this removes the layered "quilted" artifact of naive fusion
at the cost of O(N^2) pairwise inference (frames are capped by ``ga_max_frames``).

Usage
-----
    source .venv/bin/activate
    python scripts/run_cut3r.py run --config configs/cut3r_mouth.yaml
    python scripts/run_cut3r.py run --config configs/cut3r_mouth.yaml --ga

Outputs
-------
    outputs/cut3r_mouth/
        teeth_points.ply        coloured, world-frame point cloud
        camera_poses.json       per-frame cam-to-world 4x4 + focal_px + intrinsics
        per_view/               (optional) depth/conf/color/camera npz per frame
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer
import yaml

# ── resolve repo root and add CUT3R to sys.path ──────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
CUT3R = ROOT / "third_party" / "cut3r"
CUT3R_SRC = CUT3R / "src"

# CUT3R root must be importable so `import src.dust3r...` resolves (namespace pkg);
# the `src/` dir must also be importable so internal `import dust3r...` resolves.
for p in (str(CUT3R), str(CUT3R_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

# ─────────────────────────────────────────────────────────────────────────────

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = str(ROOT / "configs" / "cut3r_mouth.yaml")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _resolve_device(device_str: str) -> str:
    if device_str == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_str


def _save_ply(path: Path, pts: np.ndarray, colors: np.ndarray) -> None:
    """Write a coloured point cloud as ASCII PLY (Open3D-compatible)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pts)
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
    pts: np.ndarray, nb_neighbors: int, std_ratio: float
) -> np.ndarray:
    """Keep-mask dropping points far from their local neighbourhood (Open3D SOR)."""
    from scipy.spatial import cKDTree

    n = len(pts)
    if n <= nb_neighbors or nb_neighbors <= 0:
        return np.ones(n, dtype=bool)
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=nb_neighbors + 1, workers=-1)
    mean_dists = dists[:, 1:].mean(axis=1)
    thr = mean_dists.mean() + std_ratio * mean_dists.std()
    return mean_dists <= thr


def _radius_outlier_removal(
    pts: np.ndarray, radius: float, min_neighbors: int
) -> np.ndarray:
    """Keep-mask dropping points with too few neighbours within ``radius``."""
    from scipy.spatial import cKDTree

    n = len(pts)
    if radius <= 0 or min_neighbors <= 0 or n == 0:
        return np.ones(n, dtype=bool)
    tree = cKDTree(pts)
    counts = tree.query_ball_point(pts, r=radius, workers=-1, return_length=True)
    return (counts - 1) >= min_neighbors


def _collect_frames(input_path: Path, frame_stride: int, max_frames: int) -> tuple[list[str], str | None]:
    """Return a list of image paths plus an optional temp dir to clean up.

    If ``input_path`` is a folder, its images are listed directly. If it is a
    video, frames are decoded to a temp dir using ``frame_stride`` / ``max_frames``.
    """
    if input_path.is_dir():
        paths = sorted(
            str(p) for p in input_path.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise FileNotFoundError(f"No images found in {input_path}")
        if max_frames and len(paths) > max_frames:
            step = max(1, len(paths) // max_frames)
            paths = paths[::step][:max_frames]
        return paths, None

    if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise FileNotFoundError(
            f"{input_path} is neither an image folder nor a known video file."
        )

    import cv2

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video {input_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, frame_stride)
    indices = list(range(0, total, stride))
    if max_frames and len(indices) > max_frames:
        indices = indices[:max_frames]

    tmpdir = tempfile.mkdtemp(prefix="cut3r_frames_")
    paths = []
    for out_i, fi in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            break
        fp = str(Path(tmpdir) / f"{out_i:06d}.jpg")
        cv2.imwrite(fp, frame)
        paths.append(fp)
    cap.release()
    if not paths:
        raise FileNotFoundError(f"No frames decoded from {input_path}")
    typer.echo(
        f"Decoded {len(paths)} frames from video "
        f"(total={total}, stride={stride}, max_frames={max_frames or '∞'})"
    )
    return paths, tmpdir


def _build_views(img_paths: list[str], image_size: int):
    """Replicate CUT3R demo `prepare_input` for the images-only case."""
    from src.dust3r.utils.image import load_images

    images = load_images(img_paths, size=image_size, verbose=False)
    views = []
    for i in range(len(images)):
        img = images[i]["img"]
        views.append({
            "img": img,
            "ray_map": torch.full((img.shape[0], 6, img.shape[-2], img.shape[-1]), torch.nan),
            "true_shape": torch.from_numpy(images[i]["true_shape"]),
            "idx": i,
            "instance": str(i),
            "camera_pose": torch.from_numpy(np.eye(4, dtype=np.float32)).unsqueeze(0),
            "img_mask": torch.tensor(True).unsqueeze(0),
            "ray_mask": torch.tensor(False).unsqueeze(0),
            "update": torch.tensor(True).unsqueeze(0),
            "reset": torch.tensor(False).unsqueeze(0),
        })
    return views


def _forward_backward_permutations(n: int, interval: int = 2) -> list[list[int]]:
    """Frame orderings used by CUT3R's demo_ga to generate pairwise predictions.

    Sequence 0 is the natural order; for each anchor i we add a forward pass
    starting at i and a backward pass ending at i, so every frame gets paired
    (via the recurrent state) with frames across the whole clip.
    """
    original = list(range(n))
    result = [original]
    for i in range(1, n):
        result.append(original[i::interval])
        result.append(original[: i + 1][::-interval])
    return result


def _listify(elems):
    return [x for e in elems for x in e]


def _collate_with_cat(whatever, lists: bool = False):
    """Port of demo_ga.collate_with_cat (batches lists of view/pred dicts)."""
    if isinstance(whatever, dict):
        return {k: _collate_with_cat(vals, lists=lists) for k, vals in whatever.items()}
    if isinstance(whatever, (tuple, list)):
        if len(whatever) == 0:
            return whatever
        elem = whatever[0]
        T = type(whatever)
        if elem is None:
            return None
        if isinstance(elem, (bool, float, int, str)):
            return whatever
        if isinstance(elem, tuple):
            return T(_collate_with_cat(x, lists=lists) for x in zip(*whatever))
        if isinstance(elem, dict):
            return {k: _collate_with_cat([e[k] for e in whatever], lists=lists) for k in elem}
        if isinstance(elem, torch.Tensor):
            return _listify(whatever) if lists else torch.cat(whatever)
        if isinstance(elem, np.ndarray):
            return (
                _listify(whatever)
                if lists
                else torch.cat([torch.from_numpy(x) for x in whatever])
            )
        return sum(whatever, T())


def _run_global_alignment(
    img_paths: list[str],
    image_size: int,
    model,
    device: str,
    niter: int,
    lr: float,
    schedule: str,
    pair_interval: int,
):
    """Pairwise CUT3R inference + DUSt3R-style global alignment (demo_ga port).

    Jointly refines per-frame depth, poses and intrinsics so the per-frame
    pointmaps agree *before* fusion — the principled fix for the layered
    "quilted" artifact of naive pointmap concatenation.

    Returns the same geometry tuple as ``_extract_geometry``:
    (pts_world, colors, confs, cam2world, focal, pp).
    """
    from src.dust3r.inference import inference
    from src.dust3r.utils.image import load_images
    from cloud_opt.dust3r_opt import global_aligner, GlobalAlignerMode

    images = load_images(img_paths, size=image_size, verbose=False)
    n = len(images)

    def _make_view(i: int) -> dict:
        img = images[i]["img"]
        return {
            "img": img,
            "ray_map": torch.full(
                (img.shape[0], 6, img.shape[-2], img.shape[-1]), torch.nan
            ),
            "true_shape": torch.from_numpy(images[i]["true_shape"]),
            "idx": i,
            "instance": str(i),
            "camera_pose": torch.from_numpy(np.eye(4, dtype=np.float32)).unsqueeze(0),
            "img_mask": torch.tensor(True).unsqueeze(0),
            "ray_mask": torch.tensor(False).unsqueeze(0),
            "update": torch.tensor(True).unsqueeze(0),
            "reset": torch.tensor(False).unsqueeze(0),
        }

    permutations = [
        p for p in _forward_backward_permutations(n, interval=pair_interval) if len(p) >= 2
    ]
    typer.echo(
        f"GA: building pairwise predictions — {len(permutations)} sequence passes "
        f"over {n} frames (cost grows ~quadratically with frame count) …"
    )

    output: dict = {"view1": [], "view2": [], "pred1": [], "pred2": []}
    edges = []
    for seq_i, permute in enumerate(permutations):
        seq_views = [_make_view(i) for i in permute]
        outputs, _ = inference(seq_views, model, device)
        for k in range(1, len(outputs["views"])):
            output["view1"].append(outputs["views"][0])
            output["view2"].append(outputs["views"][k])
            output["pred1"].append(outputs["pred"][0])
            output["pred2"].append(outputs["pred"][k])
            edges.append((outputs["views"][0]["idx"], outputs["views"][k]["idx"]))
        if (seq_i + 1) % 20 == 0 or seq_i + 1 == len(permutations):
            typer.echo(f"GA: sequence pass {seq_i + 1}/{len(permutations)} ({len(edges)} edges)")

    # Same edge ordering as demo_ga (groups forward/backward edges deterministically).
    order = sorted(
        range(len(edges)),
        key=lambda x: (
            edges[x][0] > edges[x][1],
            edges[x][1] if edges[x][0] > edges[x][1] else edges[x][0],
            edges[x][0] if edges[x][0] > edges[x][1] else edges[x][1],
        ),
    )
    for key in ("view1", "view2", "pred1", "pred2"):
        output[key] = _collate_with_cat([output[key][i] for i in order])

    typer.echo(f"GA: optimizing {len(edges)} pairwise edges (niter={niter}, lr={lr}) …")
    with torch.enable_grad():
        scene = global_aligner(
            output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=True
        )
        scene.compute_global_alignment(init="mst", niter=niter, schedule=schedule, lr=lr)
    scene.clean_pointcloud()

    pts3d = scene.get_pts3d()
    confs = scene.get_conf(mode="none")
    poses = scene.get_im_poses()
    focals = scene.get_focals()
    pps = scene.get_principal_points()

    pts_world = [p.detach().cpu().unsqueeze(0) for p in pts3d]
    colors = [torch.from_numpy(img).unsqueeze(0) for img in scene.imgs]
    conf_list = [c.detach().cpu().unsqueeze(0) for c in confs]
    cam2world = poses.detach().cpu()
    focal = focals.detach().cpu().reshape(-1)
    pp = pps.detach().cpu()
    return pts_world, colors, conf_list, cam2world, focal, pp


def _extract_geometry(outputs: dict, use_pose: bool):
    """Headless port of CUT3R demo `prepare_output`.

    Returns world-frame per-view pointmaps, colours, confidences, cam2world 4x4
    matrices, focals and principal points — without launching the viser viewer.
    """
    from src.dust3r.post_process import estimate_focal_knowing_depth
    from src.dust3r.utils.camera import pose_encoding_to_camera
    from src.dust3r.utils.geometry import geotrf

    preds = outputs["pred"]
    views = outputs["views"]

    pts3ds_self = torch.cat([p["pts3d_in_self_view"].cpu() for p in preds], 0)  # [B,H,W,3]
    conf_self = [p["conf_self"].cpu() for p in preds]

    pr_poses = [pose_encoding_to_camera(p["camera_pose"].clone()).cpu() for p in preds]

    if use_pose:
        pts_world = [geotrf(pose, pself.unsqueeze(0)) for pose, pself in zip(pr_poses, pts3ds_self)]
        confs = conf_self
    else:
        pts_world = [p["pts3d_in_other_view"].cpu() for p in preds]
        confs = [p["conf"].cpu() for p in preds]

    colors = [0.5 * (v["img"].permute(0, 2, 3, 1).cpu() + 1.0) for v in views]

    B, H, W, _ = pts3ds_self.shape
    pp = torch.tensor([W // 2, H // 2]).float().repeat(B, 1)
    focal = estimate_focal_knowing_depth(pts3ds_self, pp, focal_mode="weiszfeld")

    cam2world = torch.cat(pr_poses)  # [B,4,4]
    return pts_world, colors, confs, cam2world, focal, pp


def _save_poses(path: Path, img_paths, cam2world, focal, pp) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c2w = cam2world.cpu().numpy()
    fpx = focal.cpu().numpy().reshape(-1)
    pp_np = pp.cpu().numpy()
    poses = []
    for i, img_path in enumerate(img_paths):
        poses.append({
            "image": str(img_path),
            "focal_px": float(fpx[i]),
            "principal_point_px": [float(pp_np[i, 0]), float(pp_np[i, 1])],
            "cam2world": c2w[i].tolist(),
        })
    with open(path, "w") as f:
        json.dump(poses, f, indent=2)
    typer.echo(f"Saved {len(poses)} camera poses → {path}")


def _save_per_view(out_dir: Path, pts_world, colors, confs, cam2world, focal, pp) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    c2w = cam2world.cpu().numpy()
    fpx = focal.cpu().numpy().reshape(-1)
    pp_np = pp.cpu().numpy()
    for i, (pts, col, conf) in enumerate(zip(pts_world, colors, confs)):
        K = np.eye(3, dtype=np.float32)
        K[0, 0] = K[1, 1] = fpx[i]
        K[0, 2], K[1, 2] = pp_np[i, 0], pp_np[i, 1]
        np.savez(
            out_dir / f"{i:06d}.npz",
            points=pts.squeeze(0).cpu().numpy(),
            color=col.squeeze(0).cpu().numpy(),
            conf=conf.squeeze(0).cpu().numpy(),
            cam2world=c2w[i],
            intrinsics=K,
        )
    typer.echo(f"Saved per-view npz for {len(pts_world)} frames → {out_dir}")


# ── core pipeline ─────────────────────────────────────────────────────────────

def run_cut3r_pipeline(
    config_path: str,
    max_frames: int | None,
    min_conf_thr: float | None,
    global_alignment: bool | None = None,
) -> None:
    cfg = _load_config(config_path)

    input_path = ROOT / cfg["input_path"]
    output_dir = ROOT / cfg["output_dir"]
    model_path = ROOT / cfg["model_path"]
    device = _resolve_device(cfg.get("device", "auto"))
    image_size: int = int(cfg.get("image_size", 512))
    frame_stride: int = int(cfg.get("frame_stride", 1))
    _max_frames: int = max_frames if max_frames is not None else int(cfg.get("max_frames", 0))
    online: bool = bool(cfg.get("online", False))
    use_pose: bool = bool(cfg.get("use_pose", True))
    _min_conf_thr: float = (
        min_conf_thr if min_conf_thr is not None else float(cfg.get("min_conf_thr", 1.5))
    )
    save_per_view: bool = bool(cfg.get("save_per_view", False))

    ga_enabled: bool = (
        global_alignment
        if global_alignment is not None
        else bool(cfg.get("global_alignment", False))
    )
    ga_niter: int = int(cfg.get("ga_niter", 300))
    ga_lr: float = float(cfg.get("ga_lr", 0.01))
    ga_schedule: str = str(cfg.get("ga_schedule", "linear"))
    ga_pair_interval: int = int(cfg.get("ga_pair_interval", 2))
    ga_max_frames: int = int(cfg.get("ga_max_frames", 30))

    outlier_removal: bool = bool(cfg.get("outlier_removal", True))
    sor_nb_neighbors: int = int(cfg.get("sor_nb_neighbors", 20))
    sor_std_ratio: float = float(cfg.get("sor_std_ratio", 2.0))
    ror_radius_m: float = float(cfg.get("ror_radius_m", 0.0))
    ror_min_neighbors: int = int(cfg.get("ror_min_neighbors", 8))

    typer.echo(f"Device: {device}")
    typer.echo(f"Input: {input_path}")
    typer.echo(f"Output dir: {output_dir}")
    if device != "cuda":
        typer.echo(
            "WARNING: CUT3R is CUDA-first (custom RoPE kernel). Running on CPU will "
            "be extremely slow; MPS is unsupported. Run this on the GPU cluster."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}\nRun `bash scripts/setup_cluster.sh cut3r` to download it."
        )

    # ── 1. Collect frames ────────────────────────────────────────────────────
    img_paths, tmpdir = _collect_frames(input_path, frame_stride, _max_frames)
    typer.echo(f"Frames: {len(img_paths)}")

    if ga_enabled and ga_max_frames and len(img_paths) > ga_max_frames:
        idx = np.unique(
            np.linspace(0, len(img_paths) - 1, ga_max_frames).round().astype(int)
        )
        img_paths = [img_paths[i] for i in idx]
        typer.echo(
            f"GA: subsampled to {len(img_paths)} frames (ga_max_frames={ga_max_frames}; "
            "GA cost grows quadratically with frame count)"
        )

    try:
        # ── 2. Load model ────────────────────────────────────────────────────
        from add_ckpt_path import add_path_to_dust3r
        add_path_to_dust3r(str(model_path))
        from src.dust3r.inference import inference, inference_recurrent
        from src.dust3r.model import ARCroco3DStereo

        typer.echo(f"Loading model: {model_path.name}")
        model = ARCroco3DStereo.from_pretrained(str(model_path)).to(device)
        model.eval()

        # ── 3. Inference (+ optional global alignment) ───────────────────────
        if ga_enabled:
            typer.echo("Running CUT3R with global alignment (demo_ga mode) …")
            pts_world, colors, confs, cam2world, focal, pp = _run_global_alignment(
                img_paths,
                image_size,
                model,
                device,
                niter=ga_niter,
                lr=ga_lr,
                schedule=ga_schedule,
                pair_interval=ga_pair_interval,
            )
        else:
            typer.echo("Preparing input views …")
            views = _build_views(img_paths, image_size)

            mode = "recurrent (online, constant memory)" if online else "parallel"
            typer.echo(f"Running CUT3R inference ({mode}) on {len(views)} frames …")
            infer_fn = inference_recurrent if online else inference
            outputs, _state = infer_fn(views, model, device)

            # ── 4. Extract fused geometry ────────────────────────────────────
            typer.echo(f"Extracting geometry (use_pose={use_pose}) …")
            pts_world, colors, confs, cam2world, focal, pp = _extract_geometry(
                outputs, use_pose
            )
    finally:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)

    all_confs = np.concatenate([c.reshape(-1).numpy() for c in confs])
    total = len(all_confs)
    kept = int((all_confs > _min_conf_thr).sum())
    pcts = np.percentile(all_confs, [10, 25, 50, 75, 90])
    typer.echo(
        f"Confidence stats: p10={pcts[0]:.2f} p25={pcts[1]:.2f} p50={pcts[2]:.2f} "
        f"p75={pcts[3]:.2f} p90={pcts[4]:.2f}"
    )
    typer.echo(
        f"Keeping {kept:,} / {total:,} points "
        f"({100.0 * kept / total if total else 0:.1f}%) at min_conf_thr={_min_conf_thr}"
    )
    if total and kept < 0.01 * total:
        typer.echo(
            "WARNING: <1% of points kept — lower min_conf_thr (CUT3R conf starts at 1.0)."
        )

    pts_parts, col_parts = [], []
    for pts, col, conf in zip(pts_world, colors, confs):
        pts_np = pts.reshape(-1, 3).numpy()
        col_np = col.reshape(-1, 3).numpy()
        mask = conf.reshape(-1).numpy() > _min_conf_thr
        pts_parts.append(pts_np[mask])
        col_parts.append(col_np[mask])

    pts_all = np.concatenate(pts_parts, axis=0)
    col_all = np.concatenate(col_parts, axis=0)

    valid = np.isfinite(pts_all).all(axis=1)
    pts_all, col_all = pts_all[valid], col_all[valid]
    typer.echo(f"Valid points after finite check: {len(pts_all):,}")

    # ── 5. Spatial outlier removal (kills floating streaks) ──────────────────
    if outlier_removal and len(pts_all):
        n_before = len(pts_all)
        keep = _statistical_outlier_removal(pts_all, sor_nb_neighbors, sor_std_ratio)
        pts_all, col_all = pts_all[keep], col_all[keep]
        typer.echo(
            f"Statistical outlier removal (k={sor_nb_neighbors}, std_ratio={sor_std_ratio}): "
            f"kept {len(pts_all):,} / {n_before:,}"
        )
        if ror_radius_m > 0 and len(pts_all):
            n_before = len(pts_all)
            keep = _radius_outlier_removal(pts_all, ror_radius_m, ror_min_neighbors)
            pts_all, col_all = pts_all[keep], col_all[keep]
            typer.echo(
                f"Radius outlier removal (r={ror_radius_m}m, min_neighbors={ror_min_neighbors}): "
                f"kept {len(pts_all):,} / {n_before:,}"
            )

    # ── 6. Save outputs ──────────────────────────────────────────────────────
    _save_ply(output_dir / "teeth_points.ply", pts_all, col_all)
    _save_poses(output_dir / "camera_poses.json", img_paths, cam2world, focal, pp)
    if save_per_view:
        _save_per_view(output_dir / "per_view", pts_world, colors, confs, cam2world, focal, pp)
    typer.echo("Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _run(
    config_path: str,
    max_frames: int | None,
    min_conf_thr: float | None,
    global_alignment: bool | None,
) -> None:
    try:
        run_cut3r_pipeline(config_path, max_frames, min_conf_thr, global_alignment)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    config: Annotated[str, typer.Option("--config", help="Path to YAML config.")] = DEFAULT_CONFIG,
    max_frames: Annotated[int | None, typer.Option("--max-frames", help="Cap on frames fed to the model. Overrides YAML.")] = None,
    min_conf_thr: Annotated[float | None, typer.Option("--min-conf-thr", help="Confidence threshold (CUT3R conf >= 1.0). Overrides YAML.")] = None,
    ga: Annotated[bool | None, typer.Option("--ga/--no-ga", help="Global alignment: jointly refine depth+poses before fusion. Overrides YAML.")] = None,
) -> None:
    if ctx.invoked_subcommand is None:
        _run(config, max_frames, min_conf_thr, ga)


@app.command("run")
def run_command(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    max_frames: Annotated[int | None, typer.Option("--max-frames")] = None,
    min_conf_thr: Annotated[float | None, typer.Option("--min-conf-thr")] = None,
    ga: Annotated[bool | None, typer.Option("--ga/--no-ga")] = None,
) -> None:
    _run(config, max_frames, min_conf_thr, ga)


if __name__ == "__main__":
    app()
