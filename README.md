# intraoral

## Specular highlight removal (UnReflectAnything)

**Workflow:** [UNREFLECT_WORKFLOW.md](./UNREFLECT_WORKFLOW.md) — remove enamel/saliva
highlights from intraoral frames before VGGT or MASt3R.

```bash
bash scripts/setup_unreflectanything.sh          # once
source .venv-unreflect/bin/activate
python scripts/run_unreflectanything.py run      # → data/mouth_images_diffuse/

source .venv/bin/activate
python scripts/run_pipeline_vggt_omega.py run \
  --config configs/vggt_omega_mouth_diffuse.yaml
```

## Per-patient 3D Gaussian Splatting (Track A)

**Cluster workflow:** [GSPLAT_WORKFLOW.md](./GSPLAT_WORKFLOW.md) — sync, train on GPU,
pull `gaussians.ply`, view with `viser` or SuperSplat.

Per-patient 3DGS fitting: in goes a patient's video (or rendered
trajectory), out comes a Gaussian-splat scene that renders novel views
in real time. The optimization engine is
[`gsplat`](https://github.com/nerfstudio-project/gsplat); the viewer is
[`viser`](https://github.com/nerfstudio-project/viser). Both require
CUDA, so the fitting steps below should be run on a Linux + NVIDIA box
(local or cloud). Mac is fine for data prep, viewing, and inspecting
checkpoints.

### One-time setup (CUDA box)

One shared venv (`.venv`) serves every method in this repo (VGGT, gsplat, DA3,
MASt3R, MASt3R-SLAM, CUT3R, Endo3R) on a single pinned `torch==2.5.1+cu121` —
see [CLUSTER_START.md](./CLUSTER_START.md) §3. For gsplat:

```bash
bash scripts/setup_cluster.sh vggt gsplat
source .venv/bin/activate
```

### Stage 1 — vanilla 3DGS on a held-out Teeth3DS render

Render a smooth phone-style trajectory for one held-out patient and fit
a vanilla 3DGS scene with random init and GT poses. This is the
quality bar Stage 2 has to beat.

```bash
# (1) Pick + render a test-split patient as ~80 .npz views.
python scripts/render_held_out_trajectory.py run \
    --teeth3ds-root data/teeth3ds \
    --output-root   data/gsplat_eval \
    --num-views     80

# (2) Edit configs/gsplat_vanilla.yaml -> input.path to the new subdir,
#     e.g. data/gsplat_eval/<patient>_<jaw>/

# (3) Fit (CUDA, ~3-4 min on A10/A100).
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vanilla.yaml

# Outputs:
#   outputs/gsplat_run/stage1_vanilla/gaussians.ply
#   outputs/gsplat_run/stage1_vanilla/metrics.json
#   outputs/gsplat_run/stage1_vanilla/preview/step_*_view_00.png
```

### Stage 2 — VGGT-Omega-initialized 3DGS on the same render

Same render, but seed the Gaussian cloud from VGGT-Omega's unprojected
point cloud and (optionally) replace GT poses with VGGT poses. Two
useful A/Bs:

```bash
# A) GT poses + VGGT init  (isolate the "init helped" axis):
# Edit configs/gsplat_vggt_init.yaml:
#   input.mode: synthetic_render_dir
#   input.path: data/gsplat_eval/<patient>_<jaw>
#   input.pose_source: gt
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml

# B) VGGT poses + VGGT init  (the full end-to-end story on rendered data):
# Edit the same YAML and flip:
#   input.pose_source: vggt
python scripts/run_pipeline_gsplat.py run --config configs/gsplat_vggt_init.yaml
```

Compare PSNR / SSIM / LPIPS in `metrics.json` against Stage 1 to read
off the contribution of init vs poses.

### Stage 3 — real intraoral video

Same script, just point the YAML at a real video. There are no GT
poses, so VGGT supplies both poses and init.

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

Open the resulting splat in the viewer (next section) to eyeball the
sim-to-real gap.

### Stage 4 — sim-to-real translation (optional)

Only land if Stage 3 looks bad. The package
`src/tooth3d/sim2real/` ships an `IdentityTranslator` stub plus the
abstract `ImageTranslator` interface. To enable real translation,
implement a `CycleGANTranslator` (or similar) in
`tooth3d.sim2real.translator` — the rest of the plumbing point is
documented in that module's docstring.

### Stage 5 — viewer / demo

```bash
python scripts/viewer_gsplat.py show \
    --checkpoint outputs/gsplat_run/stage2_vggt_init/gaussians.ply \
    --port 8080
# then open http://<host>:8080 in any browser
```

The same `gaussians.ply` is also the standard 3DGS PLY layout, so you
can drag it into:

- [SuperSplat](https://playcanvas.com/supersplat/editor) — web GUI, no install
- [antimatter15/splat](https://github.com/antimatter15/splat) — minimal WebGL viewer
- mkkellogg's [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D)

Use one of those for a zero-install advisor / patient demo when you
don't want to run `viser` on a server.

### Mac-side preview

If you only want to inspect the *init* point cloud (e.g. on a Mac
before launching the full fit on a CUDA box), use the `preview-init`
subcommand — it skips training entirely:

```bash
python scripts/run_pipeline_gsplat.py preview-init \
    --config configs/gsplat_vggt_init.yaml \
    --output-ply outputs/gsplat_run/init_preview.ply
```
