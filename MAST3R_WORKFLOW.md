# MASt3R — Intraoral Reconstruction Workflow

End-to-end reference for running MASt3R on intraoral images, either locally
on your Mac (Apple Silicon MPS) or on the Jetstream2 GPU cluster.

**Optional pre-step:** remove specular highlights with
[UNREFLECT_WORKFLOW.md](./UNREFLECT_WORKFLOW.md) and use
`configs/mast3r_mouth_diffuse.yaml` instead of `mast3r_mouth.yaml`.

Remote: `exouser@149.165.154.195`

---

## 1 — Sync code to cluster

Run from your **Mac** (`/Users/mahsaabadian/MachineLearning/intraoral`):

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Code + configs + scripts + third_party/mast3r (excludes venvs, outputs, git)
rsync -avhP \
  --exclude '.venv*/' \
  --exclude 'outputs/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  ./ exouser@149.165.154.195:~/intraoral/

# Input images (skip if already on cluster)
rsync -avhP data/mouth_images/ exouser@149.165.154.195:~/intraoral/data/mouth_images/
```

---

## What MASt3R Does

MASt3R (Matching And Stereo 3D Reconstruction) jointly estimates camera poses
and a dense 3D point cloud from a set of unordered images — no depth model,
no TSDF fusion. It works in two stages:

1. **Pairwise forward pass** — every image pair is fed through the
   `AsymmetricMASt3R` ViT-L encoder/decoder, producing dense 3D point maps
   and feature descriptors.
2. **Sparse global alignment** — a coarse-to-fine optimiser aligns all
   pairwise predictions into a consistent world-frame point cloud and
   recovers per-camera focal lengths and poses.

Key differences from DA3 / VGGT-Omega:

| | MASt3R | DA3 / VGGT-Omega |
|---|---|---|
| Depth estimation | Pairwise, geometry-based | Per-frame, feed-forward |
| Fusion | Global alignment (optimiser) | TSDF / unproject |
| Depth scale | Absolute metric (no tuning) | Requires `depth_scale` knob |
| Memory | O(N²) pairs | O(N) frames |
| Good for | Small–medium frame sets | Large video sequences |

---

## Inputs Available

| Path | Contents |
|------|----------|
| `data/mouth_images/` | 9 extracted mouth frames (`000000.png` – `000008.png`) |
| `data/mouth_images_diffuse/` | Highlight-free copies (see [UNREFLECT_WORKFLOW.md](./UNREFLECT_WORKFLOW.md)) |
| `data/mouth.mp4` | Full intraoral video (extract more frames with ffmpeg if needed) |

---

## 2 — One-time setup (Mac, first run only)

Clone MASt3R and create the virtual environment.  Run from your **Mac**:

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# MASt3R is already cloned under third_party/mast3r (with DUSt3R submodule).
# If starting on a fresh machine:
# git clone --recursive https://github.com/naver/mast3r third_party/mast3r

# Reuse the shared venv (one .venv per machine; create it if missing)
python3 -m venv .venv          # skip if .venv exists
source .venv/bin/activate

pip install --upgrade pip
pip install torch torchvision  # Mac: plain wheels (MPS); no CUDA index needed
pip install -r third_party/mast3r/dust3r/requirements.txt
pip install -r third_party/mast3r/requirements.txt
pip install roma   # explicit install; listed in mast3r reqs but sometimes missed
```

Verify:

```bash
source .venv/bin/activate
python -c "
import sys
sys.path.insert(0, 'third_party/mast3r')
sys.path.insert(0, 'third_party/mast3r/dust3r')
from mast3r.model import AsymmetricMASt3R
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
print('MASt3R OK')
"
```

---

## 3 — Run MASt3R on mouth frames

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral
source .venv/bin/activate

python scripts/run_mast3r.py run \
  --config configs/mast3r_mouth.yaml
```

The model checkpoint (`~1.1 GB`) downloads automatically from Hugging Face
on the first run and is cached in `~/.cache/huggingface/`.

Expected console output:

```
Device: mps
Image dir: .../data/mouth_images
Output dir: .../outputs/mast3r_mouth
Images: 9
Loading model: naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric
Loading images …
Image pairs: 72
Running sparse_global_alignment  (coarse: lr=0.07, niter=300  |  fine: lr=0.01, niter=300)
Extracting dense point cloud …
Valid points after confidence filtering (thr=1.5): ~200 000
Saved … points → outputs/mast3r_mouth/teeth_points.ply
Saved 9 camera poses → outputs/mast3r_mouth/camera_poses.json
Done.
```

Outputs:

```
outputs/mast3r_mouth/
  teeth_points.ply        coloured point cloud  ← view with visualize_reconstruction.py
  camera_poses.json       per-image cam-to-world 4×4 + focal_px
  cache/                  intermediate forward-pass cache (safe to delete after run)
```

---

## 4 — View the result

**Run this on your Mac, not on the cluster.** The Open3D viewer needs a display.
Pull results first if you ran on the cluster:

```bash
# === MAC: pull results (skip if you ran locally) ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP \
  exouser@149.165.154.195:~/intraoral/outputs/mast3r_mouth/ \
  ./outputs/mast3r_mouth/

# === MAC: view ===
source .venv/bin/activate   # needs open3d

# Mesh (smoother — recommended)
python scripts/visualize_reconstruction.py show \
  --mode mesh \
  --mesh outputs/mast3r_mouth/teeth_mesh.ply

# Point cloud (blockier — raw MASt3R subsampled anchors)
python scripts/visualize_reconstruction.py show \
  --mode points \
  --points outputs/mast3r_mouth/teeth_points.ply
```

### Cleaner surface — Poisson reconstruction from the point cloud

`teeth_mesh.ply` is built per-view (overlapping depth sheets → messy surface). If
the **point cloud looks good but the mesh doesn't**, rebuild the surface from the
cleaned cloud with screened Poisson reconstruction instead:

```bash
source .venv/bin/activate   # needs open3d
python scripts/visualize_reconstruction.py mesh \
  --points outputs/mast3r_mouth/teeth_points.ply \
  --out outputs/mast3r_mouth/teeth_mesh_poisson.ply
```

This removes outliers, estimates oriented normals, runs Poisson, and trims the
lowest-density vertices (the inflated "balloon" regions). Tuning knobs:

| Flag | Default | Effect |
|------|---------|--------|
| `--depth` | `9` | Octree depth; `8` = smoother, `10` = more detail + noise |
| `--density-quantile` | `0.05` | Trim lowest-density verts; raise to `0.1`–`0.15` to cut more balloons |
| `--sor-neighbors` / `--sor-std-ratio` | `20` / `2.0` | Pre-clean outliers; lower std ratio = more aggressive |
| `--normal-k` | `30` | Neighbours for normal estimation |
| `--no-show` | — | Save without opening the viewer |

If `.venv` is missing on your Mac: `python3 -m venv .venv && source .venv/bin/activate && pip install open3d typer`

### Patchy / spiky mesh?

Two separate issues:

**Point cloud looks tiled** — MASt3R uses a subsampled anchor grid (`subsample: 8` by default). Lower to `2` on cluster for denser points.

**Mesh has long spikes / porcupine artifacts** — caused by triangulating across depth discontinuities at low confidence (`min_conf_thr: 0.5`). The mesh now uses:
- `min_conf_thr_mesh: 1.0` (higher bar than the point cloud)
- `max_edge_length_m: 0.03` (drops faces with edges > 3 cm)

Always view **`teeth_mesh.ply`**, not `teeth_points.ply`, for surface visualization.

Other improvements:
1. **More frames** — extract more images from `mouth.mp4` (see §6).
2. **Sequential scene graph** — for video frames, try `scene_graph: swin` instead of `complete`.
3. **Fix CUDA on cluster** — a CPU/broken-CUDA run produces garbage geometry.

Viewer controls:

| Input | Action |
|-------|--------|
| Left drag | Rotate |
| Shift + left drag | Pan |
| Scroll wheel | Zoom |
| `S` | Save screenshot |

---

## 5 — Key config knobs

Edit `configs/mast3r_mouth.yaml`:

| Field | Default | Effect |
|-------|---------|--------|
| `image_dir` | `data/mouth_images` | Input image folder |
| `output_dir` | `outputs/mast3r_mouth` | Where PLY + JSON land |
| `device` | `auto` | `auto` → mps (Mac) / cuda (cluster) / cpu |
| `scene_graph` | `complete` | `complete` (all pairs) · `swin` (sliding window) · `logwin` |
| `lr1` / `niter1` | `0.07` / `300` | Coarse alignment learning rate / iterations |
| `lr2` / `niter2` | `0.01` / `300` | Fine refinement learning rate / iterations |
| `opt_depth` | `true` | Also optimise depth maps during fine pass |
| `min_conf_thr` | `0.5` | Confidence cutoff for point cloud (lower = more points, more noise) |
| `min_conf_thr_mesh` | `1.0` | Higher cutoff for mesh — prevents spiky triangles |
| `max_edge_length_m` | `0.03` | Drop mesh faces with edges longer than 3 cm |
| `subsample` | `2` | Anchor grid spacing in px (`8` = blocky; `2`/`1` = smoother, slower) |
| `export_mesh` | `true` | Also write `teeth_mesh.ply` (use this for viewing) |
| `shared_intrinsics` | `false` | Force all views to share one focal length |
| `matching_conf_thr` | `0.0` | Minimum matching confidence before falling back to regression |
| `outlier_removal` | `true` | Strip floating "porcupine" streaks the confidence cutoff misses |
| `sor_nb_neighbors` | `20` | Neighbours used by statistical outlier removal |
| `sor_std_ratio` | `2.0` | Lower = more aggressive floater removal (try `1.0`–`1.5` if still noisy) |
| `ror_radius_m` | `0.0` | Radius outlier removal radius in metres (`0` = off; e.g. `0.005`) |
| `ror_min_neighbors` | `8` | Min neighbours within `ror_radius_m` to keep a point |

CLI overrides (bypass YAML):

```bash
python scripts/run_mast3r.py run \
  --config configs/mast3r_mouth.yaml \
  --min-conf-thr 1.0 \
  --niter1 200 \
  --niter2 200
```

---

## 6 — Extracting more frames from `mouth.mp4`

9 frames may not be enough for good coverage. Extract more with ffmpeg:

```bash
# Every 5th frame
mkdir -p data/mouth_images_dense
ffmpeg -i data/mouth.mp4 -vf "select=not(mod(n\,5))" -vsync vfr \
  data/mouth_images_dense/%06d.png

# Or at a fixed rate, e.g. 2 fps
ffmpeg -i data/mouth.mp4 -vf fps=2 data/mouth_images_dense/%06d.png
```

Then update `image_dir` in the YAML or pass `--config` pointing at a new
config file.  With more frames, switch `scene_graph` from `complete` to
`swin` (sliding window) to avoid O(N²) pair explosion:

```yaml
scene_graph: swin    # connects each frame to its nearest neighbours only
```

---

## 7 — Cluster run (CUDA)

### 7a — Sync code + data to cluster

Run everything from your **Mac**.

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Code, configs, scripts, third_party/mast3r (excludes venvs, outputs, git)
rsync -avhP \
  --exclude '.venv*/' \
  --exclude 'outputs/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  ./ exouser@149.165.154.195:~/intraoral/

# Input images (skip if already on cluster)
rsync -avhP data/mouth_images/ exouser@149.165.154.195:~/intraoral/data/mouth_images/

# Source video (skip if already on cluster or only using extracted frames)
rsync -avhP data/mouth.mp4 exouser@149.165.154.195:~/intraoral/data/mouth.mp4
```

Verify on the cluster:

```bash
ssh exouser@149.165.154.195
ls ~/intraoral/data/mouth_images/
```

### 7b — Setup on cluster (one-time)

Uses the shared `.venv` (one env for all methods, pinned cu121 torch — see
[CLUSTER_START.md](./CLUSTER_START.md) §3). The script also compiles the RoPE
CUDA kernel (~2× faster attention):

```bash
ssh exouser@149.165.154.195
cd ~/intraoral

bash scripts/setup_cluster.sh mast3r
source .venv/bin/activate

# Must pass before running MASt3R
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available — see Troubleshooting'; print('CUDA OK:', torch.cuda.get_device_name(0))"
```

Verify:

```bash
python -c "
import sys
sys.path.insert(0, 'third_party/mast3r')
sys.path.insert(0, 'third_party/mast3r/dust3r')
from mast3r.model import AsymmetricMASt3R
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
print('MASt3R OK')
"
```

### 7c — Run on cluster

```bash
ssh exouser@149.165.154.195
cd ~/intraoral && source .venv/bin/activate

python scripts/run_mast3r.py run \
  --config configs/mast3r_mouth.yaml
```

> The config has `device: auto` which will pick CUDA automatically.
> No YAML edit needed.

### 7d — Sync results back to Mac

Run from your **Mac**:

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

rsync -avhP \
  exouser@149.165.154.195:~/intraoral/outputs/mast3r_mouth/ \
  ./outputs/mast3r_mouth/
```

Check what landed:

```bash
ls outputs/mast3r_mouth/
# teeth_points.ply   camera_poses.json   cache/
```

---

## 8 — Quick reference (all-in-one copy-paste)

```bash
# === MAC: sync code + data to cluster ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' --exclude '__pycache__/' \
  --exclude '*.pyc' --exclude '.git/' ./ exouser@149.165.154.195:~/intraoral/
rsync -avhP data/mouth_images/ exouser@149.165.154.195:~/intraoral/data/mouth_images/

# === CLUSTER: run ===
ssh exouser@149.165.154.195
cd ~/intraoral && source .venv/bin/activate
python scripts/run_mast3r.py run --config configs/mast3r_mouth.yaml

# === MAC: pull results ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP exouser@149.165.154.195:~/intraoral/outputs/mast3r_mouth/ ./outputs/mast3r_mouth/

# === MAC: view ===
source .venv/bin/activate
python scripts/visualize_reconstruction.py show \
  --mode points \
  --points outputs/mast3r_mouth/teeth_points.ply
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `No images found in …` | Wrong `image_dir` in YAML | Check path; must be relative to repo root |
| HuggingFace download hangs | No network / rate limit | Set `HF_TOKEN` or download checkpoint manually |
| `Warning: cannot find cuda-compiled version of RoPE2D` | RoPE kernel not compiled | Expected on Mac (MPS); compile kernel on cluster for speed |
| MPS out of memory | Too many pairs | Reduce frames with `--max-images 6`, or switch to `scene_graph: swin` |
| Spiky / porcupine mesh | Low-conf pixels triangulated across depth jumps | View `teeth_mesh.ply` (not points); uses `min_conf_thr_mesh: 1.0` + `max_edge_length_m: 0.03` |
| Blocky grid of scattered patches | `min_conf_thr` too high (demo default `1.5`) | Lower to `0.3`–`0.5`; intraoral confidences are much lower than outdoor scenes |
| Only ~6k points in PLY | Same as above — 99.5% of points filtered out | Re-run with `--min-conf-thr 0.5` and `clean_depth: false` |
| Floating spikes / "porcupine" streaks | Low-conf floaters smeared along view rays | Enabled by default now (`outlier_removal: true`); lower `sor_std_ratio` to `1.0`–`1.5` and/or set `ror_radius_m: 0.005` to remove more |
| Very noisy point cloud | `min_conf_thr` too low | Raise to `0.7`–`1.0` in YAML or via `--min-conf-thr` |
| Sparse / thin reconstruction | `min_conf_thr` too high | Lower to `0.3` or `0.5` |
| `No module named 'roma'` | `roma` not installed | `pip install roma` (then verify with `python -c "import roma"`) |
| `No module named 'open3d'` on cluster | Viewer run on headless cluster | View on **Mac** with `source .venv/bin/activate`; rsync results first |
| `torch.cuda.is_available()` → `False`, driver too old (12020) | PyTorch CUDA build newer than cluster driver | Reinstall pinned cu121 torch (see below); fallback to cu118 |
| Disconnected fragments | Too few overlapping frames | Extract more frames from `mouth.mp4` |

### CUDA driver mismatch (`found version 12020`, `cuda.is_available()` False)

Your cluster driver supports **CUDA 12.2** but PyTorch was likely installed with a **newer** CUDA runtime (e.g. from `pip install torch` without the cu121 index).

On the cluster:

```bash
cd ~/intraoral
source .venv/bin/activate

pip uninstall torch torchvision -y
pip install -c constraints.txt torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If still `False`, try the older cu118 build:

```bash
pip uninstall torch torchvision -y
pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Also confirm the GPU is visible: `nvidia-smi`
