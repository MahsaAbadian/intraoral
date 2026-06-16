"""
Sim-to-real appearance translation (Stage 4, optional).

This package is intentionally a STUB. The Stage 4 work only kicks in if
the Stage 3 visual inspection (real intraoral video + VGGT-init 3DGS)
shows a meaningful appearance gap vs the synthetic Teeth3DS renders.

When that happens, the recommended path is:

  1. Collect a small (synthetic, real) frame pool from
     ``data/synth_teeth3ds/`` and a real intraoral video like
     ``data/mouth.mp4``.
  2. Train a CycleGAN-style or Pix2Pix-style translator under
     ``tooth3d.sim2real.translator`` so it maps synthetic-looking RGB
     frames into the real-camera appearance domain.
  3. Apply the translator either:
       - *upstream* of 3DGS: translate the training views before fitting
         (so the splats absorb the real appearance), or
       - *downstream* of 3DGS: render novel views from the splat scene
         then translate (cheaper, lets you keep one fit per patient).

Until that gap is confirmed, the default implementation here is an
identity passthrough so callers can wire the translator into the
pipeline without conditional plumbing.
"""
from tooth3d.sim2real.translator import IdentityTranslator, ImageTranslator

__all__ = ["ImageTranslator", "IdentityTranslator"]
