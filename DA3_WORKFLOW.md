# Depth Anything 3 — Cluster Workflow

End-to-end reference for syncing code, running DA3 on `exouser@149.165.155.39`,
and viewing results locally.

Replace `<remote>` with `exouser@149.165.155.39` throughout.

---

## 1 — Sync code to cluster

Run from your **Mac** (`/Users/mahsaabadian/MachineLearning/intraoral`):

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Code + configs (fast; excludes venvs, outputs, git history)
rsync -avhP \
  --exclude '.venv*/' \
  --exclude 'outputs/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  ./ exouser@149.165.155.39:~/intraoral/

# Video (skip if already on cluster)
rsync -avhP data/mug.mp4 exouser@149.165.155.39:~/intraoral/data/
```

---

## 2 — One-time setup on cluster

Only needed on a **fresh instance**. Venvs are not rsynced.

DA3 installs into the **shared `.venv`** (one env for all methods, pinned
cu121 torch — see [CLUSTER_START.md](./CLUSTER_START.md) §3):

```bash
ssh exouser@149.165.155.39
cd ~/intraoral

bash scripts/setup_cluster.sh da3
source .venv/bin/activate
```

Verify:

```bash
python -c "import torch; print('cuda:', torch.cuda.is_available())"
python -c "from depth_anything_3.api import DepthAnything3; print('DA3 ok')"
```

---

## 3 — Run Depth Anything 3

### 3a — Multi-view reconstruction (DA3-LARGE-1.1)

Estimates depth **and** camera poses jointly. Produces a fused mesh from all frames.

```bash
ssh exouser@149.165.155.39
cd ~/intraoral && source .venv/bin/activate

python scripts/run_pipeline_da3.py run \
  --config configs/depth_anything_v3_mug.yaml
```

Key config knobs (`configs/depth_anything_v3_mug.yaml`):

| Field | Default | Effect |
|-------|---------|--------|
| `frame_stride` | 3 | sample every Nth frame |
| `max_frames` | 220 | cap on total frames |
| `invert_depth` | false | DA3-LARGE-1.1 outputs true depth — do **not** invert |
| `fusion_method` | tsdf | `tsdf` or `unproject` |
| `min_depth_m` / `max_depth_m` | 0.10 / 1.20 | depth clip range in metres |

Outputs:

```
outputs/depth_anything_v3_mug_run/
  frames/          extracted input frames
  depth_vis/       colourised depth previews (INFERNO: dark=near, bright=far)
  reconstruction/
    teeth_mesh.ply
    teeth_points.ply
```

> **`invert_depth` note:** DA3-LARGE-1.1's `Prediction.depth` is metric depth
> (near = small value). Setting `invert_depth: true` treats it as disparity and
> folds the scene inside-out — producing a warped sheet instead of a mug.
> Always keep it `false` for this checkpoint.

---

### 3b — Single-frame metric reconstruction (DA3METRIC-LARGE)

Uses EXIF focal length (`focal_length_35mm: 23` from the phone's EXIF) to
produce absolute metric depth via `focal_px × depth / 300`.

```bash
python scripts/run_single_frame_da3.py run \
  --config configs/depth_anything_v3_mug_metric.yaml \
  --no-invert-depth --depth-scale 1.0 \
  --min-depth-m 0.05 --max-depth-m 0.60 \
  --mesh-method poisson
```

Outputs:

```
outputs/depth_anything_v3_mug_metric_run/
  single_frame/
    depth_vis/
    reconstruction/
      teeth_mesh.ply
      teeth_points.ply
```

> **When to use this:** single best frame, absolute scale, no pose estimation.
> Adjust `--max-depth-m` upward if the mug top gets clipped; lower it to
> exclude the table surface behind the mug.

---

## 4 — Sync results back to Mac

Run from your **Mac**:

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Multi-view run
rsync -avhP \
  exouser@149.165.155.39:~/intraoral/outputs/depth_anything_v3_mug_run/ \
  ./outputs/depth_anything_v3_mug_run/

# Metric single-frame run
rsync -avhP \
  exouser@149.165.155.39:~/intraoral/outputs/depth_anything_v3_mug_metric_run/ \
  ./outputs/depth_anything_v3_mug_metric_run/
```

---

## 5 — View results locally

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral
source .venv/bin/activate

# Multi-view result
python scripts/visualize_reconstruction.py show \
  --mesh   outputs/depth_anything_v3_mug_run/reconstruction/teeth_mesh.ply \
  --points outputs/depth_anything_v3_mug_run/reconstruction/teeth_points.ply

# Metric single-frame result
python scripts/visualize_reconstruction.py show \
  --mesh   outputs/depth_anything_v3_mug_metric_run/single_frame/reconstruction/teeth_mesh.ply \
  --points outputs/depth_anything_v3_mug_metric_run/single_frame/reconstruction/teeth_points.ply
```

Viewer controls:

| Input | Action |
|-------|--------|
| Left drag | Rotate |
| Shift + left drag | Pan |
| Scroll wheel | Zoom |
| `S` | Save screenshot |

---

## 6 — Quick reference (all-in-one copy-paste)

```bash
# === MAC: sync code ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' ./ exouser@149.165.155.39:~/intraoral/

# === CLUSTER: run ===
ssh exouser@149.165.155.39
cd ~/intraoral && source .venv/bin/activate
python scripts/run_pipeline_da3.py run --config configs/depth_anything_v3_mug.yaml

# === MAC: pull results ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP exouser@149.165.155.39:~/intraoral/outputs/depth_anything_v3_mug_run/ ./outputs/depth_anything_v3_mug_run/

# === MAC: view ===
source .venv/bin/activate
python scripts/visualize_reconstruction.py show \
  --mesh   outputs/depth_anything_v3_mug_run/reconstruction/teeth_mesh.ply \
  --points outputs/depth_anything_v3_mug_run/reconstruction/teeth_points.ply
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Warped plane / spiky sheet | `invert_depth: true` on a depth-output model | Set `invert_depth: false` in YAML |
| Disconnected fragments | TSDF pose error too large | Switch to `fusion_method: unproject` |
| Mug clipped flat on top | `max_depth_m` too low | Raise to e.g. `0.80` |
| Table dominates the mesh | Background not masked | Lower `max_depth_m` or raise `min_depth_m` |
| `No module named depth_anything_3` | Not installed in `.venv` | `bash scripts/setup_cluster.sh da3` |
| CUDA OOM | Too many views | Add `--max-views 12` to the run command |
