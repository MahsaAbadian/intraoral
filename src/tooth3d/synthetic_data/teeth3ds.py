"""
Teeth3DS dataset loader.

Each patient in the Teeth3DS dataset (https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges)
contributes two scans, one per jaw:
    <patient_id>_upper.obj  + <patient_id>_upper.json
    <patient_id>_lower.obj  + <patient_id>_lower.json

The JSON sidecar contains a per-vertex FDI tooth label list and a per-vertex
instance id list (both have length == number of vertices in the OBJ).

License: CC BY-NC-ND 4.0 (research / non-commercial use only).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class TeethScan:
    """One Teeth3DS scan (single jaw)."""

    patient_id: str
    jaw: str  # "upper" or "lower"
    vertices: np.ndarray  # [V, 3] float32, scanner units (millimeters)
    faces: np.ndarray  # [F, 3] int32
    labels: np.ndarray  # [V] int32, FDI tooth labels (0 = gingiva)
    instances: np.ndarray  # [V] int32, per-tooth instance ids (0 = gingiva)

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def centroid_mm(self) -> np.ndarray:
        return self.vertices.mean(axis=0)

    @property
    def extent_mm(self) -> np.ndarray:
        return self.vertices.max(axis=0) - self.vertices.min(axis=0)


def _load_obj_vertices_and_faces(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Lightweight OBJ reader that only keeps ``v`` and ``f`` lines.

    Teeth3DS OBJs are simple (no textures, no normals, single object), so we
    parse them by hand to avoid a hard dependency on trimesh just for loading.
    Falls back to trimesh if available and the parse looks degenerate.
    """
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    with obj_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = []
                for token in parts:
                    head = token.split("/")[0]
                    if head:
                        idx.append(int(head) - 1)
                if len(idx) >= 3:
                    for i in range(1, len(idx) - 1):
                        faces.append((idx[0], idx[i], idx[i + 1]))

    if not vertices or not faces:
        try:
            import trimesh

            mesh = trimesh.load(str(obj_path), process=False, force="mesh")
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            f = np.asarray(mesh.faces, dtype=np.int32)
            return verts, f
        except Exception as exc:
            raise RuntimeError(f"Failed to parse OBJ {obj_path}: {exc}") from exc

    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def load_scan(obj_path: str | Path, json_path: str | Path | None = None) -> TeethScan:
    """Load one Teeth3DS scan from disk.

    If ``json_path`` is not given, the matching sidecar JSON is inferred from
    the OBJ path (same stem, ``.json`` extension).
    """
    obj_path = Path(obj_path)
    if json_path is None:
        json_path = obj_path.with_suffix(".json")
    json_path = Path(json_path)

    if not obj_path.is_file():
        raise FileNotFoundError(f"OBJ not found: {obj_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Label JSON not found: {json_path}")

    vertices, faces = _load_obj_vertices_and_faces(obj_path)

    meta = json.loads(json_path.read_text())
    labels = np.asarray(meta.get("labels", []), dtype=np.int32)
    instances = np.asarray(meta.get("instances", []), dtype=np.int32)

    if labels.shape[0] != vertices.shape[0]:
        raise ValueError(
            f"Label/vertex count mismatch in {obj_path.name}: "
            f"{labels.shape[0]} labels vs {vertices.shape[0]} vertices"
        )

    jaw = str(meta.get("jaw", "")).lower()
    if jaw not in {"upper", "lower"}:
        stem = obj_path.stem.lower()
        if stem.endswith("upper"):
            jaw = "upper"
        elif stem.endswith("lower"):
            jaw = "lower"
        else:
            jaw = "unknown"

    patient_id = str(meta.get("id_patient", "")) or obj_path.stem.split("_")[0]

    return TeethScan(
        patient_id=patient_id,
        jaw=jaw,
        vertices=vertices,
        faces=faces,
        labels=labels,
        instances=instances,
    )


def iter_teeth3ds_scans(root: str | Path) -> Iterator[TeethScan]:
    """Yield every ``TeethScan`` found under ``root`` (recursive)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Teeth3DS root not found: {root}")

    for obj_path in sorted(root.rglob("*.obj")):
        json_path = obj_path.with_suffix(".json")
        if not json_path.is_file():
            continue
        try:
            yield load_scan(obj_path, json_path)
        except Exception as exc:
            print(f"[teeth3ds] skipped {obj_path.name}: {exc}")
            continue


def list_patient_ids(root: str | Path) -> list[str]:
    """Return the unique patient ids present under ``root``."""
    ids = set()
    for obj_path in Path(root).rglob("*.obj"):
        json_path = obj_path.with_suffix(".json")
        if not json_path.is_file():
            continue
        try:
            meta = json.loads(json_path.read_text())
        except Exception:
            continue
        pid = meta.get("id_patient")
        if pid:
            ids.add(str(pid))
    return sorted(ids)
