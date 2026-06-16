# CUT3R — Intraoral Reconstruction Workflow

End-to-end reference for running [CUT3R](https://github.com/CUT3R/CUT3R)
(*Continuous 3D Perception Model with Persistent State*, CVPR 2025 Oral) on
intraoral video / images.

**Optional pre-step:** remove specular highlights with
[UNREFLECT_WORKFLOW.md](./UNREFLECT_WORKFLOW.md) and use
`configs/cut3r_mouth_diffuse.yaml` instead of `cut3r_mouth.yaml`.

**Optional pre-step — quality-gated frame selection.** Instead of CUT3R's fixed
`frame_stride`, pick the *sharpest, least-specular* frame per window and drop
blurry / blown-out frames entirely (cheap, CPU-only, runs on Mac):

```bash
source .venv/bin/activate
python scripts/select_frames.py run \
  --input data/mouth.mp4 \
  --output data/mouth_frames_selected \
  --window 5          # replaces frame_stride: 5
```

Then point `input_path` in the YAML at `data/mouth_frames_selected/` (folder
input ignores `frame_stride`). Use `--dry-run` to inspect per-frame
sharpness / specular scores before writing anything; tuning knobs are
`--min-sharpness-ratio` (default 0.5 × median) and `--max-specular-frac`
(default 0.10). A `selection.json` manifest with all scores is written next to
the frames.

Remote: `exouser@149.165.154.195`

> **CUDA-first.** CUT3R uses a custom RoPE CUDA kernel and DPT decoder; it is
> meant to run on the GPU cluster. CPU works but is extremely slow, and Apple
> MPS is unsupported. Use your Mac only for syncing and viewing results.

---

## What CUT3R Does

CUT3R is a **stateful recurrent transformer**. It ingests a stream of frames and
maintains a persistent internal state; for every new frame it reads from that
state to regress:

1. a **metric-scale per-pixel pointmap** (dense 3D geometry), and
2. the frame's **camera intrinsics + extrinsics**,

all in a single shared world coordinate frame — no global bundle adjustment, no
explicit pose graph. Accumulating the per-frame pointmaps gives an online dense
reconstruction that grows as frames arrive.

Key differences from the other methods in this repo:

| | CUT3R | MASt3R | SLAM3R |
|---|---|---|---|
| Input | video / image stream | unordered images | video |
| Camera poses | ✅ intrinsics + extrinsics | ✅ (+ metric scale) | ❌ |
| Metric scale | ✅ out of the box | ✅ (metric ckpt) | ❌ |
| Fusion | recurrent state (online) | global alignment (optimiser) | sliding-window registration |
| Memory | linear in #frames (parallel) or constant (`online`) | O(N²) pairs | O(N) |

> ⚠️ **On hallucinated geometry.** CUT3R can also infer *unobserved* regions by
> probing virtual views. This repo's `run_cut3r.py` does **not** use that mode —
> it only fuses geometry from frames the camera actually saw. Treat any future
> use of virtual-view probing as decorative, not metric, for dental measurement.

---

## Inputs Available

| Path | Contents |
|------|----------|
| `data/mouth.mp4` | Full intraoral video (CUT3R's natural input) |
| `data/mouth_images/` | 9 extracted mouth frames |
| `data/mouth_images_diffuse/` | Highlight-free copies (see UNREFLECT_WORKFLOW.md) |

---

## 1 — One-time setup (cluster, CUDA)

The consolidated setup script installs CUT3R into the **shared `.venv`** (one
env for all methods — see [CLUSTER_START.md](./CLUSTER_START.md) §3): clones
the repo, installs deps, downloads the checkpoint (~1–2 GB from Google Drive
via `gdown`), and builds the RoPE kernel.

```bash
ssh exouser@149.165.169.76
cd ~/intraoral
bash scripts/setup_cluster.sh cut3r
```

Verify:

```bash
source .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(); print('CUDA OK:', torch.cuda.get_device_name(0))"
ls third_party/cut3r/src/cut3r_512_dpt_4_64.pth
```

If `gdown` fails (Drive rate limit), download `cut3r_512_dpt_4_64.pth` manually
from the [CUT3R README](https://github.com/CUT3R/CUT3R#download-checkpoints)
and place it in `third_party/cut3r/src/`.

---

## 2 — Sync code + data to cluster

Run from your **Mac** (`/Users/mahsaabadian/MachineLearning/intraoral`):

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Code + configs + scripts (excludes venvs, outputs, git, the big checkpoint).
# third_party/cut3r is re-cloned on the cluster by setup_cluster.sh, so skip it here.
rsync -avhP \
  --exclude '.venv*/' \
  --exclude 'outputs/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  --exclude 'third_party/' \
  ./ exouser@149.165.169.76:~/intraoral/

# Input video (skip if already on cluster)
rsync -avhP data/mouth.mp4 exouser@149.165.154.195:~/intraoral/data/mouth.mp4
```

---

## 3 — Run CUT3R

```bash
ssh exouser@149.165.154.195
cd ~/intraoral && source .venv/bin/activate

python scripts/run_cut3r.py run --config configs/cut3r_mouth.yaml
```

Expected console output:

```
Device: cuda
Input: .../data/mouth.mp4
Output dir: .../outputs/cut3r_mouth
Decoded 100 frames from video (total=..., stride=5, max_frames=100)
Frames: 100
Loading model: cut3r_512_dpt_4_64.pth
Preparing input views …
Running CUT3R inference (parallel) on 100 frames …
Extracting geometry (use_pose=True) …
Confidence stats: p10=... p50=... p90=...
Keeping ... points at min_conf_thr=1.5
Saved ... points → outputs/cut3r_mouth/teeth_points.ply
Saved 100 camera poses → outputs/cut3r_mouth/camera_poses.json
Done.
```

Outputs:

```
outputs/cut3r_mouth/
  teeth_points.ply      coloured world-frame point cloud
  camera_poses.json     per-frame cam2world 4×4 + focal_px + principal point
  per_view/             (only if save_per_view: true) depth/conf/color/camera npz
```

### Out of memory?

The default `inference` path holds every frame on the GPU at once (memory grows
linearly). Two fixes:

1. Lower `max_frames` / raise `frame_stride` in the YAML.
2. Set `online: true` to use CUT3R's recurrent one-frame-at-a-time path
   (constant memory, slower).

### Optional: global alignment (`--ga`)

Plain CUT3R fuses per-frame pointmaps **as predicted** — small per-frame
depth/pose inconsistencies stack into layered "shells" (the quilted/waffle
texture). Global alignment (port of CUT3R's `demo_ga.py`) builds pairwise
predictions between frames and runs the DUSt3R optimizer to **jointly refine
depth, poses and intrinsics** so the pointmaps agree before fusion:

```bash
python scripts/run_cut3r.py run --config configs/cut3r_mouth.yaml --ga
```

Cost grows **quadratically** with frame count (pairwise inference passes), so
frames are evenly subsampled to `ga_max_frames` (default 30) first. Tune
`ga_niter` / `ga_lr` / `ga_max_frames` in the YAML. Outputs land in the same
files (`teeth_points.ply`, `camera_poses.json`, `per_view/`), so the TSDF step
below works on GA output unchanged — the two combine well.

---

## 4 — View the result

**Run on your Mac.** Pull results first:

```bash
# === MAC: pull ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP \
  exouser@149.165.169.76:~/intraoral/outputs/cut3r_mouth/ \
  ./outputs/cut3r_mouth/

# === MAC: view (reuses the shared viewer) ===
source .venv/bin/activate   # needs open3d
python scripts/visualize_reconstruction.py show \
  --mode points \
  --points outputs/cut3r_mouth/teeth_points.ply
```

CUT3R outputs a point cloud (no mesh). For a smoother surface, rebuild with
screened Poisson reconstruction using the same tool as the MASt3R workflow:

```bash
python scripts/visualize_reconstruction.py mesh \
  --points outputs/cut3r_mouth/teeth_points.ply \
  --out outputs/cut3r_mouth/teeth_mesh_poisson.ply
```

---

## 5 — TSDF fusion (fix the quilted texture)

The concatenated point cloud stacks ~100 slightly misaligned per-frame depth
"shells" → wavy grid texture + speckle holes. TSDF fusion integrates every
frame's depth map into a shared truncated signed distance volume, so
overlapping observations **average into one surface** instead of layering,
then extracts a mesh via marching cubes.

Requires the per-view dumps (`save_per_view: true`, now the default in
`configs/cut3r_mouth.yaml`). Runs on the **Mac** — pull `per_view/` first:

```bash
# === MAC ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP exouser@149.165.154.195:~/intraoral/outputs/cut3r_mouth/ ./outputs/cut3r_mouth/

source .venv/bin/activate   # needs open3d
python scripts/fuse_tsdf.py \
  --per-view outputs/cut3r_mouth/per_view \
  --out-dir outputs/cut3r_mouth

# view the fused mesh
python scripts/visualize_reconstruction.py show --mode mesh \
  --mesh outputs/cut3r_mouth/tsdf_mesh.ply
```

Outputs: `tsdf_mesh.ply` (marching-cubes mesh) and `tsdf_points.ply` (one point
per surface voxel). Knobs:

| Flag | Default | Effect |
|------|---------|--------|
| `--min-conf-thr` | `1.5` | Drop low-confidence pixels before integration |
| `--voxel-size` | `0` (auto) | Voxel edge; auto = scene diagonal / 256. Smaller = more detail, more noise |
| `--sdf-trunc-factor` | `4.0` | SDF truncation as multiple of voxel size; larger = smoother |
| `--depth-trunc` | `0` (auto) | Ignore depth beyond this; auto = 1.5 × p99 depth |
| `--every` | `1` | Integrate every Nth frame |

For best results run CUT3R with `--ga` first (consistent depth in → clean
surface out), then TSDF-fuse the resulting `per_view/`.

---

## 6 — Key config knobs

Edit `configs/cut3r_mouth.yaml`:

| Field | Default | Effect |
|-------|---------|--------|
| `input_path` | `data/mouth.mp4` | Video file or image folder (auto-detected) |
| `output_dir` | `outputs/cut3r_mouth` | Where PLY + JSON land |
| `model_path` | `third_party/cut3r/src/cut3r_512_dpt_4_64.pth` | Checkpoint (512+DPT) |
| `device` | `auto` | `auto` → cuda / cpu |
| `image_size` | `512` | 512 for the DPT ckpt, 224 for the linear ckpt |
| `frame_stride` | `2` | Keep every Nth video frame (video input only); small = more overlap for low parallax |
| `max_frames` | `0` | Cap on frames fed to the model (0 = no cap) |
| `online` | `false` | `true` → recurrent constant-memory inference |
| `use_pose` | `true` | Place per-frame points into world frame via predicted pose |
| `min_conf_thr` | `1.5` | Confidence cutoff (CUT3R conf ≥ 1.0; higher = stricter). Lower to ~1.2 if low parallax makes the cloud too sparse |
| `save_per_view` | `true` | Dump per-frame depth/conf/color/camera npz (input for `fuse_tsdf.py`) |
| `global_alignment` | `false` | Jointly refine depth+poses+intrinsics before fusion (or pass `--ga`) |
| `ga_niter` / `ga_lr` / `ga_schedule` | `300` / `0.01` / `linear` | Global-alignment optimizer settings |
| `ga_pair_interval` | `2` | Stride inside forward/backward pairing sequences |
| `ga_max_frames` | `30` | Frame cap for GA (cost is O(N²); 30 ≈ 450 pairwise edges) |
| `outlier_removal` | `true` | Strip floating streaks (statistical + optional radius) |
| `sor_nb_neighbors` / `sor_std_ratio` | `20` / `1.5` | SOR knobs; lower std ratio = more aggressive (1.5 for low-parallax floaters) |
| `ror_radius_m` / `ror_min_neighbors` | `0.0` / `8` | Radius outlier removal (metres); `0` = off |

CLI overrides (bypass YAML):

```bash
python scripts/run_cut3r.py run \
  --config configs/cut3r_mouth.yaml \
  --max-frames 60 \
  --min-conf-thr 3.0 \
  --ga
```

---

## 7 — Quick reference (all-in-one copy-paste)

```bash
# === CLUSTER: one-time setup ===
ssh exouser@149.165.154.195
cd ~/intraoral && bash scripts/setup_cluster.sh cut3r

# === MAC: sync code + video ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' --exclude '__pycache__/' \
  --exclude '*.pyc' --exclude '.git/' --exclude 'third_party/' \
  ./ exouser@149.165.154.195:~/intraoral/
rsync -avhP data/mouth.mp4 exouser@149.165.154.195:~/intraoral/data/mouth.mp4

# === CLUSTER: run (add --ga for global alignment) ===
ssh exouser@149.165.154.195
cd ~/intraoral && source .venv/bin/activate
python scripts/run_cut3r.py run --config configs/cut3r_mouth.yaml --ga

# === MAC: pull + TSDF-fuse + view ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP exouser@149.165.154.195:~/intraoral/outputs/cut3r_mouth/ ./outputs/cut3r_mouth/
source .venv/bin/activate
python scripts/fuse_tsdf.py --per-view outputs/cut3r_mouth/per_view --out-dir outputs/cut3r_mouth
python scripts/visualize_reconstruction.py show --mode mesh \
  --mesh outputs/cut3r_mouth/tsdf_mesh.ply
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `Checkpoint not found` | setup not run / gdown failed | Re-run `bash scripts/setup_cluster.sh cut3r` or download ckpt manually into `third_party/cut3r/src/` |
| `Could not import module 'PreTrainedModel'` / `torch has no attribute 'float8_e8m0fnu'` | `transformers` too new for torch 2.5.x | `pip install -c constraints.txt "transformers==4.49.0"` |
| `CUDA not available` warning, very slow | Running on CPU/Mac | Run on the cluster; verify with `torch.cuda.is_available()` |
| CUDA OOM | Too many frames in `inference` path | Raise `frame_stride`, lower `max_frames`, or set `online: true` |
| `cannot find cuda-compiled version of RoPE` / `CUDA error: device-side assert triggered` in `pos_embed.py` | RoPE CUDA kernel not built — Python fallback crashes on pose token's -1 position index | **Must build the kernel:** `cd third_party/cut3r/src/croco/models/curope && python setup.py build_ext --inplace`, then verify a `.so` file exists |
| `<1% of points kept` | `min_conf_thr` too high | Lower toward 1.0–1.5 |
| Very noisy cloud | `min_conf_thr` too low | Raise to 3–5; lower `sor_std_ratio` to 1.0–1.5 |
| Image size mismatch / bad output | `image_size` ≠ checkpoint res | Use 512 with the DPT ckpt, 224 with the linear ckpt |
| Disconnected / drifting geometry | Low overlap / jittery motion | Lower `frame_stride` for more overlap between frames |
| Quilted / waffle surface texture | Misaligned per-frame pointmap shells stacked by naive fusion | Run with `--ga` and/or TSDF-fuse the per-view dumps (`scripts/fuse_tsdf.py`) |
| GA very slow / CUDA OOM | Pairwise inference is O(N²) in frames | Lower `ga_max_frames` (default 30) or raise `ga_pair_interval` |
| TSDF mesh has holes | Voxels too small or conf threshold too strict | Raise `--voxel-size` (or lower `--min-conf-thr`) in `fuse_tsdf.py` |
