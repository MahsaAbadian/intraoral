# MASt3R-SLAM — Intraoral Reconstruction Workflow

End-to-end reference for running
[MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) (CVPR 2025) on
intraoral video.

Remote: `exouser@149.165.154.195`

> **CUDA-only, no fallback.** MASt3R-SLAM compiles CUDA kernels (`lietorch` +
> its own Gauss-Newton/matching backend). It cannot run on Mac at all — setup
> and runs happen on the cluster. The cluster **must have `nvcc`** (see §1).

---

## What MASt3R-SLAM Does

MASt3R-SLAM wraps the same MASt3R two-view prior used by `run_mast3r.py` in a
proper real-time SLAM loop:

1. **Tracking** — each frame is matched against the current keyframe using
   MASt3R pointmaps (ray-based error, no camera model assumed).
2. **Keyframing + retrieval** — new keyframes are indexed; similar past
   keyframes are retrieved for **loop closure**.
3. **Backend** — second-order global pose-graph optimisation keeps the whole
   trajectory and dense map consistent.

Key differences from the other methods in this repo:

| | MASt3R-SLAM | MASt3R (vanilla) | CUT3R |
|---|---|---|---|
| Input | video (sequential) | unordered images | video / stream |
| Global consistency | ✅ loop closure + pose graph | pairwise + global align (O(N²)) | recurrent state (can drift) |
| Camera poses | ✅ keyframe trajectory | ✅ all frames | ✅ all frames |
| Calibration | optional — improves accuracy | estimated | estimated |
| Reuses our MASt3R ckpt | ✅ same weights | — | ❌ own ckpt |

**Calibration lever:** uncalibrated mode assumes only a generic central camera.
If you know the scope intrinsics, fill `configs/mast3r_slam_intrinsics.yaml`
and set `calib:` in the mouth config — this switches residuals from ray space
to pixel space (their highest-accuracy mode).

---

## 1 — One-time setup (cluster, CUDA)

`nvcc` is a hard requirement. If the cluster doesn't have it (our Jetstream2
image didn't), install CUDA toolkit 12.1 first:

```bash
ssh exouser@149.165.154.195
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-1
echo 'export CUDA_HOME=/usr/local/cuda-12.1' >> ~/.bashrc
export CUDA_HOME=/usr/local/cuda-12.1
```

Then run the consolidated setup script — it installs into the **shared
`.venv`** (one env for all methods — see [CLUSTER_START.md](./CLUSTER_START.md)
§3), clones the repo, compiles kernels (**10–20 min**) and downloads ~2.5 GB
of checkpoints:

```bash
cd ~/intraoral
bash scripts/setup_cluster.sh mast3r-slam
```

The script skips the GUI-only `pyimgui` submodule (needs git-lfs) and patches
`main.py` so headless runs don't import the viewer stack.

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
  ./ exouser@149.165.154.195:~/intraoral/

rsync -avhP data/mouth.mp4 exouser@149.165.154.195:~/intraoral/data/mouth.mp4
```

---

## 3 — Run

```bash
ssh exouser@149.165.154.195
cd ~/intraoral && source .venv/bin/activate

python scripts/run_mast3r_slam.py run --config configs/mast3r_slam_mouth.yaml
```

The wrapper launches `main.py --no-viz` inside `third_party/mast3r-slam`, then
collects the results:

```
outputs/mast3r_slam_mouth/
  teeth_points.ply      keyframe point cloud (world frame)
  trajectory_tum.txt    keyframe trajectory (TUM: t x y z qx qy qz qw)
  camera_poses.json     per-keyframe cam2world 4×4
  keyframes/            keyframe RGB images
```

With known intrinsics (after filling `configs/mast3r_slam_intrinsics.yaml`):

```yaml
# configs/mast3r_slam_mouth.yaml
calib: configs/mast3r_slam_intrinsics.yaml
```

To force an uncalibrated run without editing the YAML: `--no-calib`.

---

## 4 — View the result

Pull to Mac and view with the shared tooling:

```bash
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP \
  exouser@149.165.154.195:~/intraoral/outputs/mast3r_slam_mouth/ \
  ./outputs/mast3r_slam_mouth/

source .venv/bin/activate
python scripts/visualize_reconstruction.py show \
  --mode points \
  --points outputs/mast3r_slam_mouth/teeth_points.ply
```

Poisson surface (same as the other workflows):

```bash
python scripts/visualize_reconstruction.py mesh \
  --points outputs/mast3r_slam_mouth/teeth_points.ply \
  --out outputs/mast3r_slam_mouth/teeth_mesh_poisson.ply
```

---

## 5 — Key config knobs

`configs/mast3r_slam_mouth.yaml` inherits MASt3R-SLAM's `config/base.yaml` and
overrides on top. Wrapper keys (`input_path`, `output_dir`, `calib`) are ours;
everything else is passed to MASt3R-SLAM.

| Field | Default | Effect |
|-------|---------|--------|
| `input_path` | `data/mouth.mp4` | Video file or image folder |
| `output_dir` | `outputs/mast3r_slam_mouth` | Where collected outputs land |
| `calib` | `""` | Path to intrinsics YAML; empty = uncalibrated |
| `single_thread` | `True` | Backend runs synchronously — reproducible batch mode |
| `dataset.subsample` | `1` | Keep every Nth frame (1 = all; low parallax wants 1) |
| `tracking.match_frac_thresh` | `0.333` | Min matched fraction before relocalization kicks in; lower (0.2) if low-texture frames keep "failing to relocalize" |
| `local_opt.min_match_frac` | `0.1` (inherited) | Min match fraction for graph factors |
| `retrieval.k` / `retrieval.min_thresh` | `3` / `5e-3` (inherited) | Loop-closure retrieval aggressiveness |

The PLY confidence cutoff in headless mode is fixed at `1.5`
(`WindowMsg.C_conf_threshold` default).

---

## 6 — Quick reference (all-in-one copy-paste)

```bash
# === CLUSTER: one-time setup ===
ssh exouser@149.165.154.195
cd ~/intraoral && bash scripts/setup_cluster.sh mast3r-slam

# === MAC: sync ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP --exclude '.venv*/' --exclude 'outputs/' --exclude '__pycache__/' \
  --exclude '*.pyc' --exclude '.git/' --exclude 'third_party/' \
  ./ exouser@149.165.154.195:~/intraoral/

# === CLUSTER: run ===
ssh exouser@149.165.154.195
cd ~/intraoral && source .venv/bin/activate
python scripts/run_mast3r_slam.py run --config configs/mast3r_slam_mouth.yaml

# === MAC: pull + view ===
cd /Users/mahsaabadian/MachineLearning/intraoral
rsync -avhP exouser@149.165.154.195:~/intraoral/outputs/mast3r_slam_mouth/ ./outputs/mast3r_slam_mouth/
source .venv/bin/activate
python scripts/visualize_reconstruction.py show --mode points \
  --points outputs/mast3r_slam_mouth/teeth_points.ply
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `nvcc / CUDA_HOME not found` from setup | No CUDA toolkit on cluster | Install toolkit 12.1 (§1), `export CUDA_HOME`, re-run setup |
| `pip install -e .` fails compiling kernels | nvcc/driver mismatch or OOM during build | Check `nvcc --version` vs driver; retry with `MAX_JOBS=4` |
| `ModuleNotFoundError: mast3r_slam_backends` | Editable install didn't finish | Re-run `pip install -c constraints.txt --no-build-isolation -e third_party/mast3r-slam` |
| `ModuleNotFoundError: imgui` | Running without the headless patch | Re-run setup (it patches `main.py`), and always pass `--no-viz` (the wrapper does) |
| `[Warning] No calibration provided` + exit | `calib` points at missing/invalid file | Fix path in YAML or run with `--no-calib` |
| Constant `Failed to relocalize` | Low-texture/low-parallax frames below match threshold | Lower `tracking.match_frac_thresh` to `0.2`; try diffuse (highlight-free) frames |
| Very few keyframes / sparse cloud | Tracker rarely adds keyframes on slow motion | Lower `tracking.match_frac_thresh` slightly; check the video actually moves |
| Drift / doubled geometry | Loop closure never fired | Raise `retrieval.k` to 5, lower `retrieval.min_thresh` |
| Build takes forever | lietorch + backend compile for many SM archs | Normal (10–20 min one-time); `MAX_JOBS=8` may help |
