# UnReflectAnything — Highlight Removal Workflow

End-to-end reference for removing specular highlights from intraoral images
before running VGGT-Omega, MASt3R, or other geometry pipelines.

Paper / project: [UnReflectAnything (CVPR 2026)](https://alberto-rota.github.io/UnReflectAnything/)

---

## What it does

Intraoral enamel and saliva produce strong specular highlights that confuse
depth and pose models. **UnReflectAnything** takes ordinary RGB images and
predicts a diffuse (highlight-free) reconstruction from a single frame — no
depth or calibration required.

Typical pipeline in this repo:

```
data/mouth.mp4  ──ffmpeg──►  data/mouth_images/
                                    │
                                    ▼
                         UnReflectAnything
                                    │
                                    ▼
                         data/mouth_images_diffuse/
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
         VGGT-Omega (configs/vggt_omega_mouth_diffuse.yaml)
         MASt3R     (configs/mast3r_mouth_diffuse.yaml)
```

---

## Inputs available

| Path | Contents |
|------|----------|
| `data/mouth.mp4` | Full intraoral video |
| `data/mouth_images/` | 9 extracted frames (`000000.png` – `000008.png`) |
| `data/mouth_images_diffuse/` | Highlight-free copies (output of this workflow) |

---

## 1 — One-time setup (Mac or Linux)

Use a **separate venv** (`.venv-unreflect`). UnReflectAnything pins
`numpy==2.4` and `torch==2.9`, which conflict with VGGT-Omega (`numpy<2`).

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

# Automated setup (recommended)
bash scripts/setup_unreflectanything.sh

# Or manual:
python3 -m venv .venv-unreflect
source .venv-unreflect/bin/activate
pip install --upgrade pip
pip install -r requirements-unreflect.txt
unreflectanything download --weights
```

Verify:

```bash
source .venv-unreflect/bin/activate
python -c "import unreflectanything; print('UnReflectAnything OK')"
unreflectanything verify --weights   # optional; may warn about HF rate limits
```

**Weights** (~3 GB total) are cached at `~/.cache/unreflectanything/weights/`.
**DINOv3 backbone** weights download from Hugging Face on first inference and
are cached under `~/.cache/huggingface/`.

---

## 2 — Extract frames from a video (optional)

If you only have a `.mp4`, extract frames first:

```bash
mkdir -p data/mouth_images

# Every 5th frame
ffmpeg -i data/mouth.mp4 -vf "select=not(mod(n\,5))" -vsync vfr \
  data/mouth_images/%06d.png

# Or at 2 fps
ffmpeg -i data/mouth.mp4 -vf fps=2 data/mouth_images/%06d.png
```

See also [MAST3R_WORKFLOW.md §6](./MAST3R_WORKFLOW.md#6--extracting-more-frames-from-mouthmp4).

---

## 3 — Remove highlights

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral
source .venv-unreflect/bin/activate

python scripts/run_unreflectanything.py run \
  --input  data/mouth_images \
  --output data/mouth_images_diffuse
```

**Custom folders:**

```bash
python scripts/run_unreflectanything.py run \
  --input  data/my_patient_frames \
  --output data/my_patient_frames_diffuse
```

**Options:**

| Flag | Default | Notes |
|------|---------|-------|
| `--input` | `data/mouth_images` | Folder of `.png` / `.jpg` images |
| `--output` | `data/mouth_images_diffuse` | Diffuse copies (same filenames) |
| `--device` | auto (`cuda` → `mps` → `cpu`) | Force `mps` on Mac if needed |
| `--batch-size` | `2` | Lower to `1` if you hit OOM on GPU |

Expected output:

```
Input:  .../data/mouth_images (9 images)
Output: .../data/mouth_images_diffuse
Device: mps
Loading UnReflectAnything model...
UnReflectAnything: 100%|██████████| ...
Done. Diffuse images saved to .../data/mouth_images_diffuse
```

**Alternative — upstream CLI** (same model, no batching wrapper):

```bash
source .venv-unreflect/bin/activate
unreflectanything inference data/mouth_images/ -o data/mouth_images_diffuse/ -d mps
```

---

## 4 — Inspect before / after

Quick side-by-side on Mac:

```bash
open data/mouth_images/000000.png data/mouth_images_diffuse/000000.png
```

Or use Preview / any image viewer. Look for reduced white glare on enamel and
less blown-out saliva patches.

---

## 5 — Run VGGT on diffuse frames

Switch back to the **main venv** (`.venv` — not `.venv-unreflect`):

```bash
source .venv/bin/activate

python scripts/run_pipeline_vggt_omega.py run \
  --config configs/vggt_omega_mouth_diffuse.yaml
```

Config highlights:

| Field | Value |
|-------|-------|
| `pipeline.input_path` | `data/mouth_images_diffuse/` |
| `pipeline.work_dir` | `outputs/vggt_omega_mouth_diffuse_run` |

Outputs:

```
outputs/vggt_omega_mouth_diffuse_run/
  frames/                    copied diffuse frames
  depth_vis/                 per-view depth colour maps
  reconstruction/
    teeth_points.ply
    teeth_mesh.ply
```

View:

```bash
python scripts/visualize_reconstruction.py show \
  --mode mesh \
  --mesh outputs/vggt_omega_mouth_diffuse_run/reconstruction/teeth_mesh.ply
```

**Different input folder?** Copy `configs/vggt_omega_mouth_diffuse.yaml` and
edit `pipeline.input_path` and `pipeline.work_dir`.

---

## 6 — Run MASt3R on diffuse frames (optional)

```bash
source .venv/bin/activate

python scripts/run_mast3r.py run \
  --config configs/mast3r_mouth_diffuse.yaml
```

Outputs land in `outputs/mast3r_mouth_diffuse/`.

---

## 7 — Cluster run (CUDA)

UnReflectAnything runs fine on CPU but is faster on GPU. On Jetstream2:

```bash
# From Mac — sync code + input frames
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP \
  --exclude '.venv*/' --exclude 'outputs/' --exclude '.git/' \
  ./ exouser@<cluster>:~/intraoral/
rsync -avhP data/mouth_images/ exouser@<cluster>:~/intraoral/data/mouth_images/

# On cluster
ssh exouser@<cluster>
cd ~/intraoral
bash scripts/setup_unreflectanything.sh
source .venv-unreflect/bin/activate

python scripts/run_unreflectanything.py run \
  --input  data/mouth_images \
  --output data/mouth_images_diffuse \
  --device cuda

# Pull diffuse frames back to Mac
exit
rsync -avhP exouser@<cluster>:~/intraoral/data/mouth_images_diffuse/ \
  ./data/mouth_images_diffuse/
```

Then run VGGT locally or on cluster using `configs/vggt_omega_mouth_diffuse.yaml`.

---

## Config reference

| File | Purpose |
|------|---------|
| `scripts/run_unreflectanything.py` | Batch highlight removal (repo wrapper) |
| `scripts/setup_unreflectanything.sh` | One-time `.venv-unreflect` setup |
| `requirements-unreflect.txt` | Pip deps for highlight-removal venv |
| `configs/vggt_omega_mouth_diffuse.yaml` | VGGT on diffuse mouth frames |
| `configs/mast3r_mouth_diffuse.yaml` | MASt3R on diffuse mouth frames |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `unreflectanything is not installed` | `source .venv-unreflect/bin/activate` then `pip install -r requirements-unreflect.txt` |
| `Weights not found` | `unreflectanything download --weights` |
| `RuntimeError: loading state_dict` / missing DINOv3 keys | Use `scripts/run_unreflectanything.py` (loads with `strict=False`); do not call `unreflect.inference()` per image without that fix |
| Slow on Mac | Normal on MPS (~30 s/image); use `--batch-size 1` if memory spikes |
| VGGT breaks after installing UnReflectAnything in `.venv` | UnReflectAnything changed numpy/torch — reinstall main deps: `pip install 'numpy<2' torch torchvision` or use separate venvs |
| `OSError: Can't load image processor for AlbeRota/DINOv3_mirror` | Needs network on first run; set `HF_TOKEN` if rate-limited |
| Output looks over-smoothed | Try upstream `--threshold` / `--dilation` via CLI; intraoral highlights are often extreme — some smoothing is expected |

---

## Quick reference (copy-paste)

```bash
# ── one-time ──
bash scripts/setup_unreflectanything.sh

# ── every new patient / frame set ──
source .venv-unreflect/bin/activate
python scripts/run_unreflectanything.py run \
  --input  data/mouth_images \
  --output data/mouth_images_diffuse

# ── VGGT on diffuse frames ──
source .venv/bin/activate
python scripts/run_pipeline_vggt_omega.py run \
  --config configs/vggt_omega_mouth_diffuse.yaml
```
