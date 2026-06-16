# Depth Anything 3 — Model Choice Summary

Brief reference for choosing among DA3 checkpoints in the intraoral reconstruction pipeline.

**Context:** We reconstruct 3D geometry from intraoral (or test) video using Depth Anything 3 (DA3). Different checkpoints optimize for different combinations of **multiview geometry** (depth + camera poses across frames) and **metric scale** (distances in real meters).

---

## What reconstruction needs

| Requirement | Meaning |
|-------------|---------|
| **Multiview geometry** | Depth and camera motion estimated jointly across many frames; enables TSDF fusion or point-cloud merging into a single 3D model. |
| **Metric scale** | Depth values represent true distance in meters (e.g. tooth spacing, arch width), not an arbitrary relative scale. |

No single lightweight checkpoint does both optimally without tradeoffs.

---

## Three DA3 checkpoints (comparison)

| Model | Multiview (poses) | Metric (meters) | Params | Typical use |
|-------|-------------------|-----------------|--------|-------------|
| **DA3-LARGE-1.1** | Yes | No (correct up to an unknown scale) | ~0.35B | Full-video 3D fusion; shape and relative geometry |
| **DA3METRIC-LARGE** | No (single frame) | Yes (requires camera focal length from EXIF) | ~0.35B | Absolute depth on one view; scale calibration |
| **DA3NESTED-GIANT-LARGE** | Yes | Yes (built-in) | ~1.4B | Full-video fusion at real-world metric scale |

---

## How each model works

### DA3-LARGE-1.1 (current default for mug / mouth video)

- Input: many frames from a video.
- Output: per-frame depth, camera extrinsics (poses), and intrinsics, estimated **jointly** so they stay self-consistent.
- Fusion: TSDF or unprojection across views → single mesh or point cloud.
- **Strength:** Good multiview shape; works well for orbiting-camera captures (mug test, intraoral sweep).
- **Limitation:** Scene scale is arbitrary unless calibrated externally. A mug may look correct in shape but not guaranteed to be exactly 9 cm tall in the mesh.
- **Note:** Model outputs true depth (near = small value). Inverting depth (`1/depth`) breaks fusion and must stay disabled.

### DA3METRIC-LARGE (monocular metric depth)

- Input: one (or independent) frame(s).
- Output: depth in meters via `metric_depth = focal_px × net_output / 300`, where `focal_px` comes from phone/camera EXIF (e.g. 35 mm equivalent focal length).
- **Strength:** Absolute scale on a single view without multiview pose estimation.
- **Limitation:** No joint pose estimation; not designed for fusing a full orbit video into one consistent 3D model.

### DA3NESTED-GIANT-LARGE (multiview + metric)

- Architecture: two internal branches — an any-view branch (like DA3-LARGE) and a metric branch (like DA3METRIC) — aligned with least-squares scaling.
- Output: multiview depth and poses with depth **already in meters** (per DA3 documentation).
- **Strength:** Single pipeline for “full video → fused 3D model at clinical/real scale.”
- **Limitations:** ~4× larger and heavier on GPU memory; different license (CC BY-NC 4.0 vs Apache 2.0 for METRIC); slower inference.

---

## Focal length — what it is, when it is needed, and when it is not

### What focal length is

**Focal length** describes how “wide” or “zoomed” the camera lens is. It affects how 3D points project onto the image:

- **Longer focal length** → narrower field of view, objects appear larger in the frame.
- **Shorter focal length** → wider field of view, more scene fits in the frame.

For algorithms we care about **focal length in pixels** (`f_x`, `f_y`), usually derived from:

- Phone **EXIF** (e.g. `Focal Length In 35mm Format: 23 mm`), converted using image width/height, or  
- A **predicted intrinsic matrix** `K` from a depth/pose model.

Example from our mug capture (Samsung-style phone, 720×1280 video):

```text
focal_px ≈ (23 / 36) × max(720, 1280) ≈ 818 pixels
```

Same physical lens for photos and video → same focal length in mm; we use the **actual frame size** when converting to pixels.

### What focal length is used for in 3D reconstruction

Focal length appears in two distinct roles:

| Role | Question it answers | Used when |
|------|-------------------|-----------|
| **Unprojection (geometry)** | “Given a pixel and a depth value, where is that point in 3D?” | Building point clouds, meshes, TSDF fusion |
| **Metric scaling** | “How do we turn the network’s raw depth into meters?” | Monocular metric depth (DA3METRIC formula) |

Both need a consistent `K` (focal length + principal point). If focal length is wrong, shapes stretch or compress (e.g. mug too flat or too deep), even when depth ordering looks fine.

### When focal length **is needed**

| Situation | Why |
|-----------|-----|
| **DA3METRIC-LARGE** | Raw output is not in meters. Official formula: `depth_m = focal_px × net_output / 300`. Without focal length, absolute scale is undefined. |
| **Single-frame metric reconstruction** | One image + depth → 3D surface requires `K` for unprojection **and** focal for the `/300` scaling step. |
| **External / custom intrinsics** | Any pipeline where you supply your own camera model instead of a learned one. |
| **Scale validation** | Comparing model-predicted `f_x` to phone EXIF to check if predicted depth is in plausible metric units. |

### When focal length **is not needed** (or should not be injected)

| Situation | Why |
|-----------|-----|
| **DA3-LARGE-1.1 multiview (our mug pipeline)** | Model predicts depth, poses, **and** intrinsics **jointly**. Those predictions are tied together; replacing `K` with phone EXIF breaks consistency and does not improve fusion. |
| **Qualitative shape only** | If you only need “does it look like a mug / arch?” and not “exactly 85 mm wide,” arbitrary scale is acceptable. |
| **DA3NESTED-GIANT-LARGE** | Metric scale is handled inside the model (metric branch + alignment). EXIF is optional, not required. |
| **Video files without EXIF** | Our `.mp4` exports had no focal metadata; we took focal length from a reference **photo** (`mug.jpg`) when using DA3METRIC. |

### What focal length is **good for**

- **Absolute depth in meters** on a single view (clinical distances, object size).
- **Correct 3D proportions** when unprojecting depth to a point cloud (no squashed or elongated geometry).
- **Cross-session comparison** when camera and EXIF are stable (same phone, same lens).
- **Sanity checks**: e.g. compare EXIF `f ≈ 818 px` to DA3-LARGE’s predicted `f_x` to see if multiview depth is roughly metric.

### What focal length is **not good for** (limitations)

- **Fixing bad multiview fusion** — wrong poses or inverted depth are separate issues; EXIF focal does not fix them (as we saw on the mug before `invert_depth: false`).
- **Replacing learned intrinsics in DA3-LARGE-1.1** — the model already outputs `K`; overriding with EXIF is ignored or harmful.
- **Compensating for cropped / resized video** — focal must match **the pixels actually fed to the model** (after resize). Using full-sensor EXIF on a downscaled 720p stream is only valid if you scale `f_x`, `f_y` accordingly (our code does this at processed resolution for DA3METRIC).
- **Depth-from-disparity confusion** — focal length does not fix treating depth as disparity (`invert_depth`); that inverts the scene regardless of `K`.

### Summary table (focal length vs pipeline)

| Pipeline | Need EXIF / known focal? | What provides intrinsics |
|----------|--------------------------|---------------------------|
| Multiview **DA3-LARGE-1.1** (current mug) | **No** | Model-predicted `K` per frame |
| Single-frame **DA3METRIC-LARGE** | **Yes** | EXIF → `K`; same focal used in `/300` formula |
| **DA3NESTED-GIANT-LARGE** | **No** (optional for checks) | Model + internal metric branch |
| **VGGT-Omega** (alternative in repo) | **No** | Model-predicted intrinsics |

### Practical takeaway for this project

- **Working mug result (multiview):** Used DA3-LARGE-1.1 **without** EXIF focal. The fix that mattered was **not inverting depth**, not adding phone focal length.
- **EXIF focal (23 mm equiv)** is implemented and relevant for the **DA3METRIC-LARGE** single-frame path when we need explicit metric meters from one frame.
- **Clinical intraoral scale** on full video will likely require **DA3NESTED-GIANT-LARGE** or multiview geometry plus a separate scale step—not EXIF alone on top of DA3-LARGE-1.1.

---

## Why phone EXIF focal length does not apply to multiview DA3-LARGE-1.1

See **Focal length** section above. In short: for **DA3-LARGE-1.1**, intrinsics are **predicted by the model** together with depth and poses. Injecting phone EXIF focal length would override that internal consistency and typically **hurts** multiview fusion.

EXIF focal is meaningful for **DA3METRIC-LARGE** (monocular metric formula) and can inform scale checks; it is **not** used in our current multiview config.

---

## Recommended choice by goal

| Goal | Recommended model |
|------|-------------------|
| Qualitative 3D shape from video (demo, pipeline validation) | **DA3-LARGE-1.1** |
| Absolute depth / size from a single frame (with known camera focal length) | **DA3METRIC-LARGE** + EXIF |
| Full-video fusion with distances in meters (e.g. clinical measurements) | **DA3NESTED-GIANT-LARGE** |
| Alternative to NESTED: multiview shape + separate scale calibration | **DA3-LARGE-1.1** + external scale (EXIF, reference object, or VGGT comparison) |

---

## Current project status (mug validation)

- **Pipeline:** `DA3-LARGE-1.1`, multiview TSDF fusion, `invert_depth: false`.
- **Result:** Coherent mug mesh from orbit video after fixing depth inversion (previously treated model output as disparity, which folded the scene).
- **EXIF focal (23 mm equiv):** Documented and wired for **DA3METRIC-LARGE** only; not active in the multiview mug run.
- **Next step for clinical scale:** Evaluate **DA3NESTED-GIANT-LARGE** on mouth video, or combine multiview geometry with a dedicated metric-scale step.

---

## Operational references

- Cluster workflow (sync, run, pull results): [`DA3_WORKFLOW.md`](../DA3_WORKFLOW.md)
- Configs: `configs/depth_anything_v3_mug.yaml` (multiview), `configs/depth_anything_v3_mug_metric.yaml` (monocular metric)
