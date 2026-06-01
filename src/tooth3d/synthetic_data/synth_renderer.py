"""
Offscreen renderer for synthetic intraoral views.

Built on pyrender (https://pyrender.readthedocs.io/) so we stay portable
across macOS (default GL backend) and Linux headless (EGL/OSMesa).

Outputs per call:
    - rgb:   ``[H, W, 3]`` uint8
    - depth: ``[H, W]`` float32, in scan-local units (i.e. millimeters for
             Teeth3DS), 0 where the camera saw the background.

Shading is intentionally simple (matte / Phong) - the plan accepts the
sim-to-real gap. A more realistic specular pass can be plugged in here later
without changing call sites.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from tooth3d.synthetic_data.camera_trajectories import CameraView


_PYRENDER_IMPORT_ERROR: ImportError | None = None
try:
    import pyrender  # type: ignore[import-not-found]
    import trimesh  # type: ignore[import-not-found]
except ImportError as exc:
    pyrender = None
    trimesh = None
    _PYRENDER_IMPORT_ERROR = exc


_INSTALL_HINT = (
    "Synthetic rendering requires `pyrender` and `trimesh`:\n"
    "  pip install pyrender trimesh PyOpenGL\n"
    "On Linux headless, also set PYOPENGL_PLATFORM=egl (or =osmesa)."
)


@dataclass
class RenderedFrame:
    rgb: np.ndarray  # [H, W, 3] uint8
    depth: np.ndarray  # [H, W] float32, mesh units
    K: np.ndarray  # [3, 3] intrinsics
    extrinsic: np.ndarray  # [3, 4] world-to-camera, OpenCV


def _opencv_to_opengl_extrinsic(extrinsic_cv: np.ndarray) -> np.ndarray:
    """
    pyrender uses an OpenGL-style camera (looking down -z, y up).
    Our extrinsics are OpenCV (looking down +z, y down). Flip y and z to
    convert between the two camera-from-world frames.
    """
    flip = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    R_cv = extrinsic_cv[:3, :3].astype(np.float64)
    t_cv = extrinsic_cv[:3, 3].astype(np.float64)
    R_gl = flip @ R_cv
    t_gl = flip @ t_cv

    cam_pose = np.eye(4, dtype=np.float64)
    cam_pose[:3, :3] = R_gl.T
    cam_pose[:3, 3] = -R_gl.T @ t_gl
    return cam_pose


class IntraoralRenderer:
    """
    A reusable pyrender offscreen renderer.

    Creating the renderer initializes an OpenGL context, which is expensive,
    so the dataset script keeps a single renderer alive across many meshes.
    """

    def __init__(
        self,
        image_size: tuple[int, int] = (518, 518),
        ambient: float = 0.2,
        background: tuple[float, float, float] = (0.02, 0.01, 0.01),
        roughness: float = 0.55,
        metallic: float = 0.0,
        platform: str | None = None,
    ) -> None:
        if pyrender is None or trimesh is None:
            raise RuntimeError(_INSTALL_HINT) from _PYRENDER_IMPORT_ERROR

        if platform is not None:
            os.environ.setdefault("PYOPENGL_PLATFORM", platform)

        self.height, self.width = image_size
        self.ambient = float(ambient)
        self.background = background
        self.roughness = float(roughness)
        self.metallic = float(metallic)

        self._renderer = pyrender.OffscreenRenderer(
            viewport_width=self.width,
            viewport_height=self.height,
            point_size=1.0,
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.delete()
            self._renderer = None

    def __enter__(self) -> "IntraoralRenderer":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def render(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        vertex_colors: np.ndarray,
        view: CameraView,
        light_jitter_seed: int | None = None,
    ) -> RenderedFrame:
        """
        Render a single (mesh, view) pair.

        Args:
            vertices: ``[V, 3]`` float, mesh units (Teeth3DS = mm).
            faces: ``[F, 3]`` int.
            vertex_colors: ``[V, 3]`` float in [0, 1].
            view: ``CameraView`` whose image_size matches this renderer.
            light_jitter_seed: optional seed for randomizing light intensity.
        """
        if (view.image_size[0], view.image_size[1]) != (self.height, self.width):
            raise ValueError(
                f"View image_size {view.image_size} doesn't match renderer "
                f"({self.height}, {self.width})."
            )

        scene = pyrender.Scene(
            bg_color=np.array(list(self.background) + [1.0], dtype=np.float32),
            ambient_light=np.array([self.ambient] * 3, dtype=np.float32),
        )

        mesh_trim = trimesh.Trimesh(
            vertices=np.asarray(vertices, dtype=np.float32),
            faces=np.asarray(faces, dtype=np.int32),
            vertex_colors=(np.clip(vertex_colors, 0.0, 1.0) * 255).astype(np.uint8),
            process=False,
        )
        # Let pyrender create its default material so vertex colors are wired
        # up correctly, then mutate roughness / metallic / alphaMode on the
        # resulting PBR material. Passing material=... to Mesh.from_trimesh
        # breaks the vertex-color path and gives uniformly white output.
        mesh_node = pyrender.Mesh.from_trimesh(mesh_trim, smooth=True)
        for primitive in mesh_node.primitives:
            mat = primitive.material
            mat.roughnessFactor = self.roughness
            mat.metallicFactor = self.metallic
            mat.alphaMode = "OPAQUE"
            mat.doubleSided = True
        scene.add(mesh_node, pose=np.eye(4))

        K = view.K
        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])
        camera = pyrender.IntrinsicsCamera(
            fx=fx, fy=fy, cx=cx, cy=cy, znear=1.0, zfar=500.0
        )
        cam_pose = _opencv_to_opengl_extrinsic(view.extrinsic)
        scene.add(camera, pose=cam_pose)

        # Three-light rig in *directional* (no distance falloff) mode.
        # Geometry is in millimeters, so PointLight 1/r^2 falloff would
        # essentially zero them out at intraoral camera distance.
        rng = np.random.default_rng(light_jitter_seed)
        key_intensity = float(rng.uniform(2.5, 4.0))
        fill_intensity = float(rng.uniform(0.6, 1.2))
        rim_intensity = float(rng.uniform(0.2, 0.6))

        key_yaw = float(rng.uniform(-15.0, 15.0))
        key_pitch = float(rng.uniform(-10.0, 10.0))
        fill_yaw = float(rng.uniform(35.0, 75.0))
        fill_pitch = float(rng.uniform(10.0, 35.0))

        cam_R = cam_pose[:3, :3]

        def _light_pose(yaw_deg: float, pitch_deg: float) -> np.ndarray:
            """Directional-light pose anchored to camera orientation."""
            yaw = np.deg2rad(yaw_deg)
            pitch = np.deg2rad(pitch_deg)
            R_pitch = np.array(
                [
                    [1, 0, 0],
                    [0, np.cos(pitch), -np.sin(pitch)],
                    [0, np.sin(pitch), np.cos(pitch)],
                ]
            )
            R_yaw = np.array(
                [
                    [np.cos(yaw), 0, np.sin(yaw)],
                    [0, 1, 0],
                    [-np.sin(yaw), 0, np.cos(yaw)],
                ]
            )
            light_pose = np.eye(4)
            light_pose[:3, :3] = cam_R @ R_yaw @ R_pitch
            light_pose[:3, 3] = cam_pose[:3, 3]
            return light_pose

        key_light = pyrender.DirectionalLight(color=np.ones(3), intensity=key_intensity)
        scene.add(key_light, pose=_light_pose(key_yaw, key_pitch))

        fill_light = pyrender.DirectionalLight(color=np.ones(3), intensity=fill_intensity)
        scene.add(fill_light, pose=_light_pose(fill_yaw, fill_pitch))

        rim_light = pyrender.DirectionalLight(color=np.ones(3), intensity=rim_intensity)
        scene.add(rim_light, pose=_light_pose(180.0 + fill_yaw, -fill_pitch))

        color, depth = self._renderer.render(scene)

        depth_out = depth.astype(np.float32)
        depth_out[depth_out <= 0.0] = 0.0
        return RenderedFrame(
            rgb=color.astype(np.uint8),
            depth=depth_out,
            K=K.astype(np.float32),
            extrinsic=view.extrinsic.astype(np.float32),
        )
