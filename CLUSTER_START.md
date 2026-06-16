# New cluster instance — startup commands

Quick reference for bringing up a **fresh Linux + NVIDIA GPU** box (e.g. Jetstream2 `exouser@<host>`) and running this project. For syncing data from your Mac, see [COPY_TO_CLUSTER.md](./COPY_TO_CLUSTER.md).

Replace placeholders:

| Placeholder | Example |
|-------------|---------|
| `<host>` | `149.165.155.39` |
| `<user>` | `exouser` |
| `<remote>` | `exouser@149.165.155.39` |
| `<project>` | `~/intraoral` |

---

## 1) First login and sanity checks

```bash
ssh <remote>
cd <project>

# GPU + driver
nvidia-smi

# OS + Python (many Jetstream images ship 3.10, not 3.11, in default apt)
lsb_release -a 2>/dev/null || cat /etc/os-release
python3 --version
which python3 python3.10 python3.11 python3.12 2>/dev/null
```

---

## 2) Sync the project from your Mac (one-time or after local edits)

From your **local** machine (`/Users/mahsaabadian/MachineLearning/intraoral`):

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

rsync -avh --progress \
  --exclude '.venv*/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  --exclude 'outputs/' \
  --exclude 'ANLLPLV7_upper_*.png' \
  ./ \
  <remote>:~/intraoral/
```

Sync **only** what you need (faster reruns):

```bash
# Code + configs
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' ./ <remote>:~/intraoral/ 

# Teeth3DS data
rsync -avhP data/teeth3ds/ <remote>:~/intraoral/data/teeth3ds/

# VGGT checkpoint (download locally first; gated on Hugging Face)
rsync -avhP checkpoints/ <remote>:~/intraoral/checkpoints/

# A specific gsplat eval render
rsync -avhP data/gsplat_eval/ANLLPLV7_upper/ <remote>:~/intraoral/data/gsplat_eval/ANLLPLV7_upper/
```

Verify on the cluster:

```bash
ssh <remote>
cd ~/intraoral
du -sh data/teeth3ds
ls checkpoints/
```

---

## 3) Virtual environment and dependencies

**Do this on every new cluster instance** after rsyncing the repo. The venv lives on the cluster disk — it is **not** copied from your Mac (rsync excludes `.venv*/`).

**One shared venv (`.venv`) runs every method** — VGGT-Omega, gsplat/3DGS, Depth Anything 3, MASt3R, MASt3R-SLAM, CUT3R, Endo3R. They all share one pinned `torch==2.5.1+cu121` (held in place by `constraints.txt`), so there is a single ~6 GB CUDA torch on disk instead of one per method.

Scripts add `src/` to `PYTHONPATH` automatically. You do **not** need `pip install -e .`. Always:

```bash
cd ~/intraoral
source .venv/bin/activate
```

### Setup — pick your components

```bash
cd ~/intraoral
bash scripts/setup_cluster.sh base            # venv + CUDA torch + repo deps (always)
bash scripts/setup_cluster.sh vggt gsplat     # add only what you need
bash scripts/setup_cluster.sh all             # everything
```

| Component | Adds | Used by |
|-----------|------|---------|
| `base` | pinned cu121 torch + `requirements.txt` + `roma` | everything |
| `vggt` | VGGT-Omega | `run_pipeline_vggt_omega.py`, gsplat VGGT init |
| `gsplat` | gsplat + viser + lpips (CUDA compile) | `run_pipeline_gsplat.py`, `viewer_gsplat.py` |
| `da3` | xformers + depth-anything-3 | `run_pipeline_da3.py` |
| `mast3r` | MASt3R clone + dust3r deps + RoPE kernel + import check | `run_mast3r.py` |
| `mast3r-slam` | MASt3R-SLAM clone + CUDA backend + ckpts (~2.5 GB, needs `nvcc`) | `run_mast3r_slam.py` |
| `cut3r` | CUT3R clone + deps + ckpt + RoPE kernel | `run_cut3r.py` |
| `endo3r` | Endo3R clone + deps + ckpts (~5 GB) + RoPE kernel | `run_endo3r.py` |

### Still-separate venvs (genuine dependency conflicts only)

| Venv | Why separate | Setup |
|------|--------------|-------|
| `.venv-unreflect` | pins numpy 2.x / torch 2.9 (conflicts with VGGT-Omega `numpy<2`) | `bash scripts/setup_unreflectanything.sh` |
| `~/RAP/.venv-rap` | separate repo, Python 3.10 + cu124 + pytorch3d/flash-attn | `bash scripts/rap_remote_setup.sh` |

---

### 3.0 System packages (Ubuntu / Jetstream2)

**Step 1 — see what Python the image already has:**

```bash
python3 --version    # Ubuntu 22.04 → often 3.10.12
```

**Step 2 — install build tools + venv for that Python** (works on most Jetstream2 Ubuntu 22.04 images):

```bash
sudo apt-get update
sudo apt-get install -y \
  python3 python3-venv python3-dev python3-pip \
  build-essential git wget unzip

nvidia-smi
```

`setup_cluster.sh` uses `python3` (must be 3.10+; Ubuntu 22.04 default is fine).

**If `python3 --version` is below 3.10** (old Ubuntu 20.04), add Python 3.11 via deadsnakes and create the venv manually with it before running the setup script:

```bash
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv python3.11-dev
python3.11 -m venv .venv   # setup_cluster.sh will reuse the existing .venv
```

RAP (separate tool) needs **Python 3.10** packages:

```bash
sudo apt-get install -y python3.10 python3.10-venv   # if not already installed
```

---

### 3.1 VGGT (fastest setup on a new instance)

No `gsplat` compile needed:

```bash
cd ~/intraoral
bash scripts/setup_cluster.sh vggt

source .venv/bin/activate

# sanity check
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
ls -lh checkpoints/vggt_omega_1b_512.pt   # must exist (rsync from Mac)
```

**Run VGGT** (mug video example):

```bash
cd ~/intraoral
source .venv/bin/activate

# ensure input video exists on the cluster
ls -lh data/mug.mp4

python scripts/run_pipeline_vggt_omega.py run --config configs/vggt_omega_mug.yaml
```

Outputs:

- `outputs/vggt_omega_mug_run/reconstruction/teeth_points.ply`
- `outputs/vggt_omega_mug_run/reconstruction/teeth_mesh.ply`
- `outputs/vggt_omega_mug_run/depth_vis/`

**Custom video:** edit `configs/vggt_omega.yaml` → `pipeline.input_path: data/your_video.mp4`, then:

```bash
python scripts/run_pipeline_vggt_omega.py run --config configs/vggt_omega.yaml
```

**CUDA out of memory:** in the YAML set `load_mode: max_size` and/or run with fewer frames:

```bash
python scripts/run_pipeline_vggt_omega.py run --config configs/vggt_omega_mug.yaml --max-views 12
```

**Checkpoint on cluster** (from your Mac):

```bash
rsync -avhP checkpoints/vggt_omega_1b_512.pt <remote>:~/intraoral/checkpoints/
rsync -avhP data/mug.mp4 <remote>:~/intraoral/data/
```

---

### 3.2 gsplat (3DGS + VGGT + viser)

The setup script handles ordering for you: pinned CUDA torch is installed first, every later install is held to it by `constraints.txt`, and `gsplat` compiles its CUDA extension against the active torch.

```bash
cd ~/intraoral
bash scripts/setup_cluster.sh vggt gsplat
```

**Activate on every new SSH session:**

```bash
cd ~/intraoral && source .venv/bin/activate
```

Optional shell alias (add to `~/.bashrc`):

```bash
echo 'alias intraoral="cd ~/intraoral && source .venv/bin/activate"' >> ~/.bashrc
source ~/.bashrc
# then: intraoral
```

**Verify the install:**

```bash
source .venv/bin/activate

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import gsplat; print('gsplat ok')"
python -c "import viser; print('viser ok')"
python -c "import tooth3d; print('tooth3d ok')"   # run from ~/intraoral with scripts, or:
python -c "import sys; sys.path.insert(0,'src'); import tooth3d; print('tooth3d ok')"
```

Expected: `cuda True` and no import errors.

**VGGT checkpoint** (not installed via pip — copy from Mac):

1. Request access: https://huggingface.co/facebook/VGGT-Omega  
2. Download `vggt_omega_1b_512.pt` locally → `checkpoints/vggt_omega_1b_512.pt`  
3. `rsync -avhP checkpoints/ <remote>:~/intraoral/checkpoints/`

---

### 3.3 Optional: Depth Anything 3 on CUDA

```bash
cd ~/intraoral
bash scripts/setup_cluster.sh da3
source .venv/bin/activate
```

```bash
python scripts/run_pipeline_da3.py run --config configs/depth_anything_v3_mug.yaml
```

On Mac (no CUDA), use `awesome-depth-anything-3` instead — see `src/tooth3d/models/depth_anything/v3.py`.

---

### 3.4 MASt3R (and CUT3R / Endo3R)

`roma` is installed by `base` (MASt3R's sparse global alignment imports it). You still
need the `mast3r` component to clone `third_party/mast3r` and build the RoPE kernel.

```bash
cd ~/intraoral
bash scripts/setup_cluster.sh mast3r
source .venv/bin/activate
```

**Verify:**

```bash
python -c "import roma; print('roma ok')"
python -c "
import sys
sys.path.insert(0, 'third_party/mast3r')
sys.path.insert(0, 'third_party/mast3r/dust3r')
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
print('MASt3R OK')
"
```

**Run on mug frames** (extract images from `data/mug.mp4` on Mac or cluster first; point
`image_dir` / `output_dir` in a YAML — copy `configs/mast3r_mouth.yaml` and set
`image_dir: data/mug_images`, `output_dir: outputs/mast3r_mug`):

```bash
mkdir -p data/mug_images
ffmpeg -i data/mug.mp4 -vf "select=not(mod(n\\,3))" -vsync vfr data/mug_images/%06d.png

python scripts/run_mast3r.py run --config configs/mast3r_mouth.yaml
```

If you only ran `base` / `da3` before and hit `No module named 'roma'`, either re-run
`bash scripts/setup_cluster.sh base` or install the one missing package:

```bash
source .venv/bin/activate
pip install -c constraints.txt roma
```

CUT3R and Endo3R use the same pattern — `bash scripts/setup_cluster.sh cut3r` or
`endo3r`. See [CUT3R_WORKFLOW.md](./CUT3R_WORKFLOW.md) and [MAST3R_WORKFLOW.md](./MAST3R_WORKFLOW.md).

---

### 3.5 Optional: RAP (`.venv-rap`, Python 3.10, separate repo)

RAP cannot share `.venv` (different Python + torch/CUDA stack: cu124, pytorch3d, flash-attn).

**Easiest — run the project installer:**

```bash
cd ~/intraoral
bash scripts/rap_remote_setup.sh
```

**Manual equivalent** (see `scripts/rap_remote_setup.sh` for the full pip list):

```bash
git clone https://github.com/PRBonn/RAP.git ~/RAP
cd ~/RAP
python3.10 -m venv .venv-rap
source .venv-rap/bin/activate

pip install --upgrade pip setuptools wheel
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu124
pip install diffusers==0.33.0 ninja
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
pip install https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install trimesh==4.6.4 lightning==2.5.2 torchmetrics==1.6.3
pip install git+https://github.com/KellerJordan/Muon
pip install --ignore-installed -r requirements_other.txt
bash ./scripts/download_weights_and_demo_data.sh
```

Activate RAP later:

```bash
cd ~/RAP && source .venv-rap/bin/activate
```

---

### 3.6 What `requirements.txt` installs (reference)

Core: `numpy`, `opencv-python`, `open3d`, `pillow`, `pyyaml`, `torch`, `torchvision`, `transformers`, `tqdm`, `typer`, `plyfile`.

Fine-tuning / synthetic (DA3 Teeth3DS training): `trimesh`, `pyrender`, `PyOpenGL`, `peft`, `safetensors`, `tensorboard`, `requests`.

**Not** in `requirements.txt` — added by `setup_cluster.sh` components:

| Package | Component |
|---------|-----------|
| CUDA torch (pinned 2.5.1+cu121) | `base` |
| roma (MASt3R / CUT3R / Endo3R) | `base` (re-asserted at end of setup) |
| gsplat, viser, lpips | `gsplat` |
| VGGT-Omega | `vggt` |
| xformers, depth-anything-3 | `da3` |
| MASt3R / CUT3R / Endo3R deps + checkpoints | `mast3r`, `mast3r-slam`, `cut3r`, `endo3r` |

All installs pass `-c constraints.txt` so no third-party requirements file can replace the pinned torch/transformers/numpy.

---

### 3.7 Reinstall / fix a broken venv

```bash
cd ~/intraoral
deactivate 2>/dev/null || true
rm -rf .venv
bash scripts/setup_cluster.sh <components you need>   # e.g. vggt gsplat
```

If `gsplat` build fails: confirm `nvidia-smi` works, `torch.cuda.is_available()` is true, and `build-essential` is installed.

---

## 4) Hugging Face (if models download on the cluster)

```bash
pip install huggingface_hub
huggingface-cli login
```

Needed for gated VGGT-Omega weights and some DA3 checkpoints.

---

## 5) Pipeline commands (CUDA)

All commands assume:

```bash
cd ~/intraoral
source .venv/bin/activate
```

### Render held-out Teeth3DS trajectory (~80 views)

```bash
python scripts/render_held_out_trajectory.py run \
  --teeth3ds-root data/teeth3ds \
  --output-root   data/gsplat_eval \
  --num-views     80
```

Preview PNGs from rendered `.npz` files:

```bash
python scripts/render_held_out_trajectory.py preview \
  --npz-dir data/gsplat_eval/<patient>_<jaw>
```

### Stage 1 — vanilla 3DGS (GT poses, random init)

Edit `configs/gsplat_vanilla.yaml` → set `input.path` to e.g. `data/gsplat_eval/ANLLPLV7_upper/`.

```bash
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vanilla.yaml
```

### Stage 2 — VGGT-init 3DGS (same render)

Edit `configs/gsplat_vggt_init.yaml` (`input.path`, `input.pose_source: gt` or `vggt`).

```bash
# GT poses + VGGT init
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml

# VGGT poses + VGGT init (flip pose_source to vggt in YAML first)
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml
```

### Stage 3 — real intraoral video

```bash
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_mouth.yaml
```

Init-only preview (no training):

```bash
python scripts/run_pipeline_gsplat.py preview-init \
  --config configs/gsplat_vggt_init.yaml \
  --output-ply outputs/gsplat_run/init_preview.ply
```

### VGGT-Omega multiview reconstruction (mug / custom video)

```bash
python scripts/run_pipeline_vggt_omega.py run --config configs/vggt_omega_mug.yaml
```

### Depth Anything 3 multiview reconstruction

```bash
python scripts/run_pipeline_da3.py run --config configs/depth_anything_v3_mug.yaml
```

### MASt3R multiview reconstruction (image folder)

Requires `bash scripts/setup_cluster.sh mast3r` once. Input must be a folder of
images (not a video) — see §3.4. Edit `image_dir` in `configs/mast3r_mouth.yaml`
(or a mug-specific copy) before running.

```bash
python scripts/run_mast3r.py run --config configs/mast3r_mouth.yaml
```

### CUT3R online reconstruction (video or image folder)

Requires `bash scripts/setup_cluster.sh cut3r` once (CUDA only). Point `input_path`
in `configs/cut3r_mouth.yaml` at `data/mug.mp4` (or a mug-specific copy).

```bash
python scripts/run_cut3r.py run --config configs/cut3r_mouth.yaml
```

### Per-view PLYs for RAP

```bash
python scripts/dump_per_view_plys.py run \
  --config configs/vggt_omega.yaml \
  --output-dir outputs/per_view_plys
```

### 3DGS viewer (on cluster, browse from laptop)

```bash
# On cluster — bind viser (use your instance's public IP or SSH tunnel)
python scripts/viewer_gsplat.py show \
  --checkpoint outputs/gsplat_run/stage2_vggt_init/gaussians.ply \
  --port 8080
```

From your Mac (port forward):

```bash
ssh -L 8080:localhost:8080 <remote>
# open http://localhost:8080
```

### RAP Gradio UI

Copy PLYs to the cluster (from Mac):

```bash
ssh <remote> 'mkdir -p ~/rap_inputs'
scp outputs/vggt_omega_run/reconstruction/teeth_points.ply \
  <remote>:~/rap_inputs/vggt.ply
```

On cluster:

```bash
ssh -L 7860:localhost:7860 <remote>
cd ~/RAP && source .venv-rap/bin/activate && python app.py
# open http://localhost:7860 on your Mac
```

---

## 6) Copy results back to your Mac

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

rsync -avhP \
  <remote>:~/intraoral/outputs/gsplat_run/ \
  ./outputs/gsplat_run/

rsync -avhP \
  <remote>:~/intraoral/outputs/vggt_omega_mug_run/ \
  ./outputs/vggt_omega_mug_run/
```

---

## 7) Typical outputs

| Run | Output dir |
|-----|------------|
| Vanilla gsplat | `outputs/gsplat_run/stage1_vanilla/` → `gaussians.ply`, `metrics.json` |
| VGGT-init gsplat | `outputs/gsplat_run/stage2_vggt_init/` |
| Mouth video | `outputs/gsplat_run/mouth_video_20views/` |
| VGGT mug | `outputs/vggt_omega_mug_run/` |
| VGGT mouth (diffuse) | `outputs/vggt_omega_mouth_diffuse_run/` |
| DA3 mug | `outputs/depth_anything_v3_mug_run/` |
| Per-view PLYs | `outputs/per_view_plys/view_*.ply` |

---

## 8) Troubleshooting

| Symptom | Fix |
|---------|-----|
| `gsplat is not installed` | `bash scripts/setup_cluster.sh gsplat` (section 3.2). |
| `VGGT-Omega is not installed` | `bash scripts/setup_cluster.sh vggt`. |
| `No module named 'roma'` | `pip install -c constraints.txt roma` or re-run `bash scripts/setup_cluster.sh base` (§3.4). Then run `bash scripts/setup_cluster.sh mast3r` if `third_party/mast3r` is missing. |
| `Could not import … sparse_global_alignment` / MASt3R clone missing | `bash scripts/setup_cluster.sh mast3r` (§3.4). |
| `checkpoint` not found | Rsync `checkpoints/vggt_omega_1b_512.pt` from Mac; check YAML `vggt.checkpoint`. |
| CUDA OOM on VGGT | In YAML: `load_mode: max_size`, lower `max_views` / `max_frames`. |
| RAP needs Python 3.10 + cu124 | Do not reuse `.venv`; use `scripts/rap_remote_setup.sh`. |
| torch suddenly broken after installing a method | A requirements file fought the pins — re-run `bash scripts/setup_cluster.sh base` (re-asserts pinned torch). |
| Disk full | One shared `.venv` replaces the old per-method venvs — delete stale `.venv-*` dirs (`rm -rf .venv-gsplat .venv-vggt .venv-da3 .venv-mast3r .venv-mast3r-slam .venv-cut3r .venv-endo3r`) and run `pip cache purge`. |
| Slow re-sync | Exclude `outputs/` and `.venv*/`; rsync only changed folders. |
| Specular highlights hurt VGGT/MASt3R | Pre-process frames with UnReflectAnything — see [UNREFLECT_WORKFLOW.md](./UNREFLECT_WORKFLOW.md). |

---

## 9) Cheat sheet (copy-paste session)

```bash
# --- on Mac: push code/data ---
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' ./ <remote>:~/intraoral/

# --- on cluster: shared venv (Ubuntu 22.04 — no python3.11 apt package needed) ---
ssh <remote>
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-dev build-essential git
cd ~/intraoral
bash scripts/setup_cluster.sh vggt
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available())"

# --- run VGGT on mug video ---
python scripts/run_pipeline_vggt_omega.py run --config configs/vggt_omega_mug.yaml

# --- on Mac: pull VGGT outputs ---
rsync -avhP <remote>:~/intraoral/outputs/vggt_omega_mug_run/ ./outputs/vggt_omega_mug_run/
```
