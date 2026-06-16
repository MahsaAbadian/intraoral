# Endo3R — Intraoral Reconstruction Workflow

End-to-end reference for running [Endo3R](https://github.com/wrld/Endo3R)
(*Unified Online Reconstruction from Dynamic Monocular Endoscopic Video*,
MICCAI 2025 Oral) zero-shot on intraoral video.

Remote: `exouser@149.165.174.126`

> **Why Endo3R?** It is a DUSt3R-family model trained on *endoscopic* video
> (SCARED, StereoMIS, C3VD, EndoMapper, Cholec80, …) — wet specular tissue,
> coaxial lighting, close-up monocular footage. That is a far smaller domain
> gap to intraoral video than CUT3R's natural-scene training set. It predicts
> globally aligned pointmaps, video depth, poses and intrinsics online, with
> an uncertainty-aware dual memory that down-weights unreliable tokens
> (blur / specularity) — exactly the failure modes of mouth footage.
>
> **CUDA-first.** Same CroCo RoPE kernel situation as CUT3R: run on the
> cluster; use the Mac only for syncing and viewing.

---

## What it produces

| | Endo3R | CUT3R |
|---|---|---|
| Training domain | endoscopy | natural scenes |
| Fusion | online dual memory (uncertainty-filtered) | recurrent state |
| Poses + intrinsics | ✅ | ✅ |
| Metric scale | ❌ scale-consistent, not metric | ✅ |
| Outputs here | `teeth_points.ply` + `camera_poses.json` | same |

> ⚠️ Endo3R output is **scale-consistent but not metric** — fine for shape
> comparison against the CUT3R cloud, not for absolute dental measurement
> without rescaling against a known reference.

---

## 1 — One-time setup (cluster, CUDA)

The consolidated setup script installs Endo3R into the **shared `.venv`** (one
env for all methods — see [CLUSTER_START.md](./CLUSTER_START.md) §3): clones
the repo into `third_party/endo3r`, installs deps, downloads `endo3r.pth`
(Google Drive via gdown) + the DUSt3R base checkpoint (~2.6 GB from NAVER),
and builds the RoPE kernel.

```bash
ssh exouser@149.165.174.126
cd ~/intraoral
bash scripts/setup_cluster.sh endo3r
```

Verify:

```bash
source .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(); print('CUDA OK:', torch.cuda.get_device_name(0))"
ls -lh third_party/endo3r/checkpoints/
# expect: endo3r.pth  DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth  raft-things.pth
```

If `gdown` fails (Drive rate limit), download `endo3r.pth` manually from the
link in the [Endo3R README](https://github.com/wrld/Endo3R#download-checkpoints)
and place it in `third_party/endo3r/checkpoints/`.

---

## 2 — Sync code + data to cluster

Run from your **Mac**:

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral

rsync -avhP \
  --exclude '.venv*/' \
  --exclude 'outputs/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.git/' \
  --exclude 'third_party/' \
  ./ exouser@149.165.174.126:~/intraoral/

# Input video (skip if already on cluster)
rsync -avhP data/mouth.mp4 exouser@149.165.174.126:~/intraoral/data/mouth.mp4
```

---

## 3 — Run Endo3R

```bash
ssh exouser@149.165.174.126
cd ~/intraoral && source .venv/bin/activate

python scripts/run_endo3r.py run --config configs/endo3r_mouth.yaml
```

Expected console output:

```
Input: .../data/mouth.mp4
Output dir: .../outputs/endo3r_mouth
Device: cuda:0 | resolution: 512 | kf_every: 1
Decoded 121 frames from video (total=243, stride=2, max_frames=∞) → .../frames
Running upstream demo: demo.py --demo_path ... --save_result
Started reconstruction for frames
Loaded result.npy: 121 views, pointmap (384, 512)
Confidence stats: p10=... p50=... p90=...
Keeping ... points at min_conf_thr=1.5
Saved ... points → outputs/endo3r_mouth/teeth_points.ply
Saved 121 camera poses → outputs/endo3r_mouth/camera_poses.json
Done.
```

Outputs:

```
outputs/endo3r_mouth/
  teeth_points.ply      conf-filtered, SOR-cleaned world-frame point cloud
  camera_poses.json     per-frame cam2world 4×4 + focal + principal point
  frames/               decoded video frames (reused on rerun)
  raw/frames/
    result.npy          upstream dump: pointmaps, conf, poses, depths, intrinsics
    depth/              per-frame depth .npy
    depth_color/        per-frame depth colourmaps (quick visual sanity check)
```

### Out of memory?

1. Lower `resolution: 320` in the YAML (their eval setting).
2. Raise `frame_stride` (fewer frames).
3. Keep `offline: false` — offline mode is O(N²) pairs and much heavier.

---

## 4 — View the result (Mac)

```bash
# === MAC: pull ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP exouser@149.165.174.126:~/intraoral/outputs/endo3r_mouth/ \
  ./outputs/endo3r_mouth/

# === MAC: view ===
source .venv/bin/activate   # needs open3d
python scripts/visualize_reconstruction.py show \
  --mode points \
  --points outputs/endo3r_mouth/teeth_points.ply
```

A/B against CUT3R on the same clip:

```bash
python scripts/visualize_reconstruction.py show \
  --mode points --points outputs/cut3r_mouth/teeth_points.ply
```

Also worth eyeballing `raw/frames/depth_color/` — per-frame depth colourmaps
show immediately whether the model understands the scene (teeth closer than
throat, smooth gradients) before any fusion concerns.

---

## 5 — Key config knobs

Edit `configs/endo3r_mouth.yaml`:

| Field | Default | Effect |
|-------|---------|--------|
| `input_path` | `data/mouth.mp4` | Video file or image folder (auto-detected) |
| `output_dir` | `outputs/endo3r_mouth` | Where PLY + JSON land |
| `resolution` | `512` | 512→512×384, 320→320×256, 224→224×224. Lower on OOM |
| `frame_stride` | `2` | Video decode stride (dense overlap helps, like CUT3R) |
| `kf_every` | `1` | demo.py keyframe interval on top of the decoded frames |
| `offline` | `false` | Pairwise + global alignment instead of online memory (O(N²), small sets only) |
| `min_conf_thr` | `1.5` | Conf cutoff (DUSt3R-family conf ≥ 1.0). Lower to ~1.2 if sparse |
| `outlier_removal` | `true` | Statistical outlier removal on the fused cloud |
| `sor_nb_neighbors` / `sor_std_ratio` | `20` / `1.5` | SOR knobs, same semantics as CUT3R pipeline |

CLI overrides:

```bash
python scripts/run_endo3r.py run --config configs/endo3r_mouth.yaml \
  --kf-every 2 --min-conf-thr 1.2
```

---

## 6 — Quick reference (all-in-one copy-paste)

```bash
# === MAC: sync code + video ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' --exclude '__pycache__/' \
  --exclude '*.pyc' --exclude '.git/' --exclude 'third_party/' \
  ./ exouser@149.165.174.126:~/intraoral/
rsync -avhP data/mouth.mp4 exouser@149.165.174.126:~/intraoral/data/mouth.mp4

# === CLUSTER: one-time setup ===
ssh exouser@149.165.174.126
cd ~/intraoral && bash scripts/setup_cluster.sh endo3r

# === CLUSTER: run ===
source .venv/bin/activate
python scripts/run_endo3r.py run --config configs/endo3r_mouth.yaml

# === MAC: pull + view ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP exouser@149.165.174.126:~/intraoral/outputs/endo3r_mouth/ ./outputs/endo3r_mouth/
source .venv/bin/activate
python scripts/visualize_reconstruction.py show --mode points \
  --points outputs/endo3r_mouth/teeth_points.ply
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `Checkpoint not found` | setup not run / gdown rate-limited | Re-run `bash scripts/setup_cluster.sh endo3r` or download `endo3r.pth` manually into `third_party/endo3r/checkpoints/` |
| `No such file: ./checkpoints/raft-things.pth` | RAFT weights missing (not in their README) | `wget -O third_party/endo3r/checkpoints/raft-things.pth https://huggingface.co/ddrfan/RAFT/resolve/main/raft-things.pth` |
| `Input type (cuda) and weight type (cpu) should be the same` | RAFT submodule left on CPU (upstream bug) | Re-run — `run_endo3r.py` auto-patches this. Or manually add `self.sf_model = self.sf_model.cuda()` after `requires_grad_(False)` in `dust3r/model.py` |
| `cannot find cuda-compiled version of RoPE` | kernel not built | `cd third_party/endo3r/croco/models/curope && python setup.py build_ext --inplace` |
| CUDA OOM | resolution / frame count | `resolution: 320`, raise `frame_stride` |
| `result.npy was not written` | upstream demo crashed | Scroll up to the demo's own traceback; run its command manually from `third_party/endo3r/` |
| `<1% of points kept` | `min_conf_thr` too high | Lower toward 1.0–1.2 |
| Very noisy cloud | conf threshold too low | Raise `min_conf_thr` to 3–5; lower `sor_std_ratio` |
| Cloud looks right but wrong size | Endo3R is not metric | Expected — rescale against a known reference (e.g. IOS scan or tooth width) |
