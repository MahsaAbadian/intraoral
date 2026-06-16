# 3D Gaussian Splatting — Cluster Workflow

End-to-end reference for syncing code, running 3DGS on `exouser@149.165.169.40`,
pulling checkpoints back to your Mac, and viewing splats locally or in the browser.

Replace `<remote>` with `exouser@149.165.169.40` throughout.

For fresh-instance setup (apt packages, venv rebuild, VGGT checkpoint), see also
[CLUSTER_START.md](./CLUSTER_START.md) §3.2. For generic rsync patterns, see
[COPY_TO_CLUSTER.md](./COPY_TO_CLUSTER.md).

---

## Overview

| Stage | Config | What it does |
|-------|--------|----------------|
| **0** | — | Render held-out Teeth3DS trajectory (~80 `.npz` views) |
| **1** | `configs/gsplat_vanilla.yaml` | Vanilla 3DGS: GT poses, random init (quality bar) |
| **2** | `configs/gsplat_vggt_init.yaml` | VGGT-init (+ optional VGGT poses) on synthetic render |
| **3** | `configs/gsplat_mouth.yaml` or `gsplat_vggt_init.yaml` | Real intraoral video: VGGT poses + VGGT init |

All fitting needs **CUDA** (the shared `.venv` — see [CLUSTER_START.md](./CLUSTER_START.md) §3). Viewing works on Mac or cluster via
`viser`, SSH port-forward, or drag-and-drop web viewers (SuperSplat).

**Have a phone video and want a splat?** Use **Stage 3 only** — skip §3a–3c (those are
synthetic Teeth3DS benchmarks). Jump to [§ Quick start — your video](#quick-start--your-video).

---

## Quick start — your video

Stages 0–2 are **not** required for a real clip. You only need: venv + VGGT checkpoint +
your `.mp4` on the cluster.

### Mac — sync video + code

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

rsync -avhP --exclude '.venv*/' --exclude 'outputs/' ./ exouser@149.165.169.40:~/intraoral/

# Your video (pick one path on the cluster)
rsync -avhP data/mouth.mp4 exouser@149.165.169.40:~/intraoral/data/
# or: rsync -avhP data/mug.mp4 exouser@149.165.169.40:~/intraoral/data/
# or: rsync -avhP /path/to/your_clip.mp4 exouser@149.165.169.40:~/intraoral/data/my_video.mp4

rsync -avhP checkpoints/vggt_omega_1b_512.pt exouser@149.165.169.40:~/intraoral/checkpoints/
```

### Cluster — create venv (once), then train on video

```bash
ssh exouser@149.165.169.40
cd ~/intraoral

# First time only — installs the shared .venv with gsplat + VGGT (see §2)
bash scripts/setup_cluster.sh vggt gsplat
source .venv/bin/activate

ls -lh data/mouth.mp4 checkpoints/vggt_omega_1b_512.pt
python -c "import torch; print('cuda:', torch.cuda.is_available())"   # must be True

# Default: data/mouth.mp4, ~20 frames, outputs/gsplat_run/mouth_video_20views/
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_mouth.yaml
```

**Different filename?** Edit `configs/gsplat_mouth.yaml` → `input.path: data/my_video.mp4`
(or copy your file to `data/mouth.mp4` and run as-is).

**More views / longer clip?** Edit the same YAML:

| Field | mouth default | Try for richer splat |
|-------|---------------|----------------------|
| `frame_stride` | 12 | 5–8 (more frames) |
| `max_frames` | 20 | 40–80 |
| `max_views` | 20 | match `max_frames` |
| `vggt.load_mode` | `max_size` | `balanced` if GPU has headroom |

### Mac — pull splat and view

```bash
rsync -avhP exouser@149.165.169.40:~/intraoral/outputs/gsplat_run/mouth_video_20views/ \
  ./outputs/gsplat_run/mouth_video_20views/

source .venv/bin/activate   # or: pip install viser
python scripts/viewer_gsplat.py show \
  --checkpoint outputs/gsplat_run/mouth_video_20views/gaussians.ply \
  --port 8080
# http://localhost:8080
```

Or drag `gaussians.ply` into [SuperSplat](https://playcanvas.com/supersplat/editor).

---

## 1 — Sync code and data to cluster

Run from your **Mac** (`/Users/mahsaabadian/MachineLearning/intraoral`):

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Code + configs (fast; excludes venvs, outputs, git)
rsync -avhP \
  --exclude '.venv*/' \
  --exclude 'outputs/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  ./ exouser@149.165.169.40:~/intraoral/
```

Sync **only what you need** for the run you are doing:

```bash
# Teeth3DS meshes (Stage 0–2)
rsync -avhP data/teeth3ds/ exouser@149.165.169.40:~/intraoral/data/teeth3ds/

# Pre-rendered eval folder (skip Stage 0 if already on cluster)
rsync -avhP data/gsplat_eval/ANLLPLV7_upper/ \
  exouser@149.165.169.40:~/intraoral/data/gsplat_eval/ANLLPLV7_upper/

# VGGT checkpoint (gated on Hugging Face — download locally first)
rsync -avhP checkpoints/vggt_omega_1b_512.pt \
  exouser@149.165.169.40:~/intraoral/checkpoints/

# Real video (Stage 3)
rsync -avhP data/mouth.mp4 exouser@149.165.169.40:~/intraoral/data/
```

---

## 2 — One-time setup on cluster

Only needed on a **fresh instance**. Venvs are not rsynced.

The shared `.venv` (one env for all methods, pinned `torch==2.5.1+cu121`) is built by the consolidated setup script:

```bash
ssh exouser@149.165.169.40
cd ~/intraoral

bash scripts/setup_cluster.sh vggt gsplat
source .venv/bin/activate
```

Verify (must print `cuda: True` before training):

```bash
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'built_cuda', torch.version.cuda); print('cuda:', torch.cuda.is_available())"
python -c "import gsplat, viser; print('gsplat + viser ok')"
ls -lh checkpoints/vggt_omega_1b_512.pt
```

### 2b — Fix `cuda: False` / “driver is too old (found version 12020)”

PyTorch prints `found version 12020` when your **driver’s max CUDA is 12.2** but the
installed `torch` wheel was built for a **newer** CUDA runtime (common if `pip install -r
requirements.txt` left a bleeding-edge CPU/default torch, or cu121 was installed without
pinning).

**Diagnose on the cluster:**

```bash
nvidia-smi
source ~/intraoral/.venv/bin/activate
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

**Fix A — driver supports CUDA 12.x** (`nvidia-smi` shows `CUDA Version: 12.x`, often 12.2):

```bash
cd ~/intraoral && source .venv/bin/activate
pip uninstall -y gsplat torch torchvision
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir gsplat viser
python -c "import torch; print('cuda:', torch.cuda.is_available())"
```

**Fix B — driver caps at CUDA 11.x** (`nvidia-smi` shows `CUDA Version: 11.4` or `11.8`):

```bash
pip uninstall -y gsplat torch torchvision
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu118
pip install --no-cache-dir gsplat viser
python -c "import torch; print('cuda:', torch.cuda.is_available())"
```

**Fix C — still `cuda: False`:** ask the cloud provider to upgrade the NVIDIA driver on
the GPU image, or launch an instance with a newer driver stack. Training will not use the
GPU until `torch.cuda.is_available()` is `True`.

Reinstall `gsplat` after every torch change — it links against the active torch + CUDA.

### 2c — Fix `CameraModelType` / `'NoneType' object has no attribute`

gsplat imported, but its **CUDA extension failed to compile** (`_C` is `None`). You
often see this even when `import gsplat` works. Typical on Jetstream if **`nvcc` is not
on PATH** or gsplat was installed before CUDA torch was fixed.

**Diagnose:**

```bash
source ~/intraoral/.venv/bin/activate
python -c "import torch; print('cuda:', torch.cuda.is_available())"
which nvcc || echo "nvcc NOT FOUND"
nvcc --version 2>/dev/null || true
python -c "from gsplat.cuda._backend import _C; print('_C:', _C)"
```

`_C` must **not** be `None`. If you see `gsplat: No CUDA toolkit found. gsplat will be
disabled.` in the output, install a CUDA toolkit (below) then reinstall gsplat.

**Fix on Ubuntu / Jetstream2:**

```bash
cd ~/intraoral && source .venv/bin/activate

# 1) CUDA compiler + headers (gsplat build needs nvcc + CUDA_HOME)
sudo apt-get update
sudo apt-get install -y build-essential ninja-build nvidia-cuda-toolkit

# 2) Point PyTorch/gsplat at the toolkit (required — pip will fail without this)
export CUDA_HOME=/usr
export PATH=/usr/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}

which nvcc && nvcc --version
python -c "import torch; print('cuda:', torch.cuda.is_available())"   # must be True

# 3) Reinstall gsplat — use --no-build-isolation so pip sees CUDA_HOME + your venv torch
pip uninstall -y gsplat
rm -rf ~/.cache/torch_extensions

pip install --no-cache-dir --no-build-isolation gsplat
# If PyPI wheel still disables CUDA, build from git (same flags):
# pip install --no-cache-dir --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git

python -c "from gsplat.cuda._backend import _C; assert _C is not None; print('gsplat CUDA ok')"
```

**Persist `CUDA_HOME` for future SSH sessions** (add once to `~/.bashrc` on the cluster):

```bash
echo 'export CUDA_HOME=/usr' >> ~/.bashrc
echo 'export PATH=/usr/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}' >> ~/.bashrc
```

If `nvcc` is still missing after apt, try `export CUDA_HOME=$(dirname $(dirname "$(command -v nvcc)"))`
after locating nvcc with `find /usr -name nvcc 2>/dev/null`.

Then re-run video training:

```bash
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_mouth.yaml
```

**Every SSH session:**

```bash
cd ~/intraoral && source .venv/bin/activate
```

---

## 3 — Run pipelines on cluster

### 3a — Stage 0: render held-out trajectory (optional)

Skip if `data/gsplat_eval/<patient>_<jaw>/` already exists on the cluster.

```bash
ssh exouser@149.165.169.40
cd ~/intraoral && source .venv/bin/activate

python scripts/render_held_out_trajectory.py run \
  --teeth3ds-root data/teeth3ds \
  --output-root   data/gsplat_eval \
  --num-views     80
```

Preview a rendered view:

```bash
python scripts/render_held_out_trajectory.py preview \
  --npz-dir data/gsplat_eval/ANLLPLV7_upper
```

Output layout (one folder per patient/jaw):

```
data/gsplat_eval/ANLLPLV7_upper/
  view_000.npz   # rgb, depth, intrinsics, extrinsics, ...
  view_001.npz
  ...
  manifest.json
```

Then set `input.path` in the YAML configs to that folder.

---

### 3b — Stage 1: vanilla 3DGS (GT poses, random init)

Edit `configs/gsplat_vanilla.yaml`:

| Field | Example | Effect |
|-------|---------|--------|
| `input.path` | `data/gsplat_eval/ANLLPLV7_upper/` | Folder of `.npz` renders |
| `input.max_views` | 80 | Cap training views |
| `output.work_dir` | `outputs/gsplat_run/stage1_vanilla` | Where artifacts land |
| `trainer.iters` | 7000 | ~3–4 min on A10/A100 |

```bash
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vanilla.yaml
```

---

### 3c — Stage 2: VGGT-init on synthetic render (A/B poses)

Edit `configs/gsplat_vggt_init.yaml`:

```yaml
input:
  mode: synthetic_render_dir
  path: data/gsplat_eval/ANLLPLV7_upper/
  pose_source: gt    # A) GT poses + VGGT init
  # pose_source: vggt   # B) VGGT poses + VGGT init
```

```bash
# A) isolate "init helped"
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml

# B) flip pose_source to vggt in YAML, change work_dir, then re-run
```

Key VGGT knobs:

| Field | Default | Effect |
|-------|---------|--------|
| `vggt.checkpoint` | `checkpoints/vggt_omega_1b_512.pt` | Must exist on cluster |
| `vggt.load_mode` | `balanced` | Use `max_size` if CUDA OOM |
| `vggt.max_views` | 24 | Subsample frames for VGGT batch |
| `init.conf_quantile` | 0.5 | Keep top depth-confidence pixels |
| `init.max_points` | 200000 | Cap init point cloud |

---

### 3d — Stage 3: real intraoral video

**Option A** — dedicated mouth config (~20 views, lower VRAM):

```bash
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_mouth.yaml
```

**Option B** — generic video config (edit path / stride / `work_dir`):

```yaml
# configs/gsplat_vggt_init.yaml
input:
  mode: video
  path: data/mouth.mp4
  pose_source: vggt
  frame_stride: 5
  max_frames: 220
  max_views: 24
output:
  work_dir: outputs/gsplat_run/real_mouth
```

```bash
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml
```

**Init-only preview** (no training — useful on Mac before a long cluster job):

```bash
python scripts/run_pipeline_gsplat.py preview-init \
  --config configs/gsplat_vggt_init.yaml \
  --output-ply outputs/gsplat_run/init_preview.ply
```

---

### Training outputs (all stages)

Under `output.work_dir` (e.g. `outputs/gsplat_run/stage2_vggt_init/`):

```
gaussians.ply          # final splat checkpoint (viewer input)
metrics.json           # held-out PSNR / SSIM / (LPIPS) over training
training_config.json   # frozen config snapshot
preview/               # step_*_view_00.png vs GT during training
vggt_frames/           # decoded frames (video mode only)
```

Compare Stage 1 vs Stage 2 with `metrics.json` to see init/pose impact.

---

## 4 — Sync results back to Mac

Run from your **Mac**:

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Stage 1
rsync -avhP \
  exouser@149.165.169.40:~/intraoral/outputs/gsplat_run/stage1_vanilla/ \
  ./outputs/gsplat_run/stage1_vanilla/

# Stage 2
rsync -avhP \
  exouser@149.165.169.40:~/intraoral/outputs/gsplat_run/stage2_vggt_init/ \
  ./outputs/gsplat_run/stage2_vggt_init/

# Mouth / real video
rsync -avhP \
  exouser@149.165.169.40:~/intraoral/outputs/gsplat_run/mouth_video_20views/ \
  ./outputs/gsplat_run/mouth_video_20views/

# Rendered eval data (if you generated it on cluster)
rsync -avhP \
  exouser@149.165.169.40:~/intraoral/data/gsplat_eval/ANLLPLV7_upper/ \
  ./data/gsplat_eval/ANLLPLV7_upper/
```

---

## 5 — View results

### 5a — viser on Mac (after rsync)

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral
source .venv/bin/activate   # or any venv with viser installed

python scripts/viewer_gsplat.py show \
  --checkpoint outputs/gsplat_run/stage2_vggt_init/gaussians.ply \
  --port 8080
```

Open **http://localhost:8080** — orbit/zoom in the browser until Ctrl-C.

If `viser` is not installed locally:

```bash
pip install viser
```

---

### 5b — viser on cluster + SSH tunnel

**Terminal 1** (cluster — keep running):

```bash
ssh exouser@149.165.169.40
cd ~/intraoral && source .venv/bin/activate

python scripts/viewer_gsplat.py show \
  --checkpoint outputs/gsplat_run/stage2_vggt_init/gaussians.ply \
  --port 8080
```

**Terminal 2** (Mac):

```bash
ssh -L 8080:localhost:8080 exouser@149.165.169.40
```

Open **http://localhost:8080** on your Mac.

---

### 5c — Zero-install web viewers (no Python)

Drag `gaussians.ply` into any of:

- [SuperSplat](https://playcanvas.com/supersplat/editor)
- [antimatter15/splat](https://github.com/antimatter15/splat)

Good for quick demos when you do not want `viser` on a server.

---

### 5d — Training previews and metrics

```bash
# Held-out render vs GT during training
open outputs/gsplat_run/stage1_vanilla/preview/step_007000_view_00.png
open outputs/gsplat_run/stage1_vanilla/preview/step_007000_view_00_gt.png

# Numbers
cat outputs/gsplat_run/stage1_vanilla/metrics.json
```

---

## 6 — Quick reference (copy-paste)

```bash
# === MAC: sync code + checkpoint + eval data ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' ./ exouser@149.165.169.40:~/intraoral/
rsync -avhP checkpoints/vggt_omega_1b_512.pt exouser@149.165.169.40:~/intraoral/checkpoints/
rsync -avhP data/gsplat_eval/ANLLPLV7_upper/ exouser@149.165.169.40:~/intraoral/data/gsplat_eval/ANLLPLV7_upper/

# === CLUSTER: Stage 1 vanilla ===
ssh exouser@149.165.169.40
cd ~/intraoral && source .venv/bin/activate
# edit configs/gsplat_vanilla.yaml -> input.path
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vanilla.yaml

# === CLUSTER: Stage 2 VGGT-init ===
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml

# === CLUSTER: Stage 3 mouth video ===
rsync -avhP data/mouth.mp4 exouser@149.165.169.40:~/intraoral/data/   # if needed
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_mouth.yaml

# === MAC: pull splats ===
rsync -avhP exouser@149.165.169.40:~/intraoral/outputs/gsplat_run/stage2_vggt_init/ \
  ./outputs/gsplat_run/stage2_vggt_init/

# === MAC: view ===
source .venv/bin/activate
python scripts/viewer_gsplat.py show \
  --checkpoint outputs/gsplat_run/stage2_vggt_init/gaussians.ply --port 8080
# http://localhost:8080
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `cuda: False`, driver too old `12020` | Default/latest torch ≠ driver CUDA | §2b: pin `torch==2.5.1` + `cu121` or `cu118`, reinstall `gsplat` |
| `CameraModelType` / `_C` is None | gsplat CUDA ext not built | §2c: set `CUDA_HOME`, install `nvidia-cuda-toolkit`, `pip install --no-build-isolation gsplat` |
| `CUDA_HOME environment variable is not set` | pip build isolation / no toolkit | §2c: `export CUDA_HOME=/usr`, then reinstall with `--no-build-isolation` |
| `gsplat is not installed` | Wrong venv | `source .venv/bin/activate`; reinstall gsplat (§2) |
| `VGGT-Omega is not installed` | Missing pip package | `pip install git+https://github.com/facebookresearch/vggt-omega.git` |
| Checkpoint not found | File not rsynced | `rsync checkpoints/vggt_omega_1b_512.pt` from Mac |
| CUDA OOM during VGGT | Too many views / resolution | YAML: `vggt.load_mode: max_size`, lower `vggt.max_views` / `input.max_views` |
| CUDA OOM during training | Too many Gaussians / views | Lower `init.max_points` or `trainer.iters`; reduce `input.max_views` |
| `gsplat` compile fails | CPU torch or no GPU | Install CUDA torch **before** `pip install gsplat`; check `nvidia-smi` |
| Empty / bad splat on video | Bad poses or init | Run `preview-init`; inspect init PLY; tighten `init.conf_quantile` |
| Viewer connection refused | Firewall / no tunnel | Use SSH `-L 8080:localhost:8080` (§5b) |
| Slow re-sync | Full repo each time | Exclude `outputs/` and `.venv*/`; rsync only `outputs/gsplat_run/<stage>/` |

---

## Related docs

| Doc | Use for |
|-----|---------|
| [CLUSTER_START.md](./CLUSTER_START.md) | Full cluster bootstrap, the shared `.venv`, RAP |
| [DA3_WORKFLOW.md](./DA3_WORKFLOW.md) | Depth Anything 3 cluster workflow |
| [COPY_TO_CLUSTER.md](./COPY_TO_CLUSTER.md) | Generic rsync / scp patterns |
| [README.md](./README.md) § Per-patient 3D Gaussian Splatting | Stage rationale and Mac-side notes |
