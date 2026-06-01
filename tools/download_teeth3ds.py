"""
Teeth3DS dataset acquisition helper.

The dataset is hosted on OSF (https://osf.io/xctdy/) in six parts and is
released under CC BY-NC-ND 4.0 (research / non-commercial use only).

OSF gates downloads behind a browser flow that doesn't play well with bare
HTTP GETs, so this script is primarily a *validator and organizer*:

    python tools/download_teeth3ds.py validate --root data/teeth3ds

If you do have direct file URLs (e.g. from a mirror), you can pass them via
``--urls`` and the script will fetch them with `requests` and unpack to the
expected layout. Otherwise, follow the printed instructions to download by
hand and drop the archives under ``data/teeth3ds/_downloads/``.

Expected on-disk layout after extraction::

    data/teeth3ds/
        <patient_id>/
            <patient_id>_upper.obj
            <patient_id>_upper.json
            <patient_id>_lower.obj
            <patient_id>_lower.json
        ...

The training pipeline only cares about that flat patient layout; the OSF
archives use a slightly nested structure that we normalize on extract.
"""
from __future__ import annotations

import json
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Annotated

import typer

ROOT_HINT = """\
Teeth3DS download instructions

  1. Open https://osf.io/xctdy/ in a browser and accept the CC BY-NC-ND 4.0
     license. You will see six dataset parts (data_part_1 ... data_part_6).
  2. Download all six archives.
  3. Put them under  <root>/_downloads/  (default: data/teeth3ds/_downloads/).
  4. Re-run:
       python tools/download_teeth3ds.py extract --root <root>
  5. Validate:
       python tools/download_teeth3ds.py validate --root <root>
"""


app = typer.Typer(add_completion=False, no_args_is_help=True)


def _extract_archive(archive: Path, target_dir: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target_dir)
    elif archive.suffix in {".tar", ".gz", ".tgz", ".bz2"} or archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as tf:
            tf.extractall(target_dir)
    else:
        raise typer.BadParameter(f"Unsupported archive type: {archive}")


def _normalize_to_patient_dirs(staging: Path, target_root: Path) -> int:
    """
    Walk a freshly-extracted dump and place each (.obj, .json) pair into
    ``target_root/<patient_id>/``. Returns the number of scans normalized.
    """
    target_root.mkdir(parents=True, exist_ok=True)
    moved = 0
    for obj_path in staging.rglob("*.obj"):
        json_path = obj_path.with_suffix(".json")
        if not json_path.is_file():
            continue
        try:
            meta = json.loads(json_path.read_text())
        except Exception:
            continue
        patient_id = str(meta.get("id_patient") or obj_path.stem.split("_")[0])
        if not patient_id:
            continue
        patient_dir = target_root / patient_id
        patient_dir.mkdir(parents=True, exist_ok=True)
        for src in (obj_path, json_path):
            dst = patient_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
        moved += 1
    return moved


@app.command()
def instructions() -> None:
    """Print download instructions and exit."""
    typer.echo(ROOT_HINT)


@app.command()
def fetch(
    urls: Annotated[list[str], typer.Option("--url", help="Direct download URL (repeatable)")],
    root: Annotated[str, typer.Option("--root")] = "data/teeth3ds",
) -> None:
    """Download archives from direct URLs into ``<root>/_downloads/``.

    OSF browser-gated URLs typically *won't* work here; this is for mirrors
    or pre-signed links.
    """
    try:
        import requests
    except ImportError as exc:
        raise typer.BadParameter(
            "Install `requests` first: pip install requests"
        ) from exc

    downloads = Path(root) / "_downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    for url in urls:
        filename = url.rstrip("/").split("/")[-1] or "download.bin"
        out = downloads / filename
        if out.exists():
            typer.echo(f"[skip] {out.name} already present")
            continue
        typer.echo(f"[get ] {url} -> {out}")
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with out.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)


@app.command()
def extract(
    root: Annotated[str, typer.Option("--root")] = "data/teeth3ds",
) -> None:
    """Extract all archives under ``<root>/_downloads/`` and normalize layout."""
    root_path = Path(root)
    downloads = root_path / "_downloads"
    staging = root_path / "_staging"

    if not downloads.is_dir():
        raise typer.BadParameter(
            f"No archives folder at {downloads}. Follow:\n\n{ROOT_HINT}"
        )

    archives = [
        p
        for p in sorted(downloads.iterdir())
        if p.is_file() and p.suffix in {".zip", ".tar", ".gz", ".tgz", ".bz2"}
        or p.name.endswith(".tar.gz")
    ]
    if not archives:
        raise typer.BadParameter(f"No archives found in {downloads}")

    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    for archive in archives:
        typer.echo(f"[extr] {archive.name}")
        _extract_archive(archive, staging)

    moved = _normalize_to_patient_dirs(staging, root_path)
    shutil.rmtree(staging, ignore_errors=True)
    typer.echo(f"[done] normalized {moved} scans into {root_path}")


@app.command()
def validate(
    root: Annotated[str, typer.Option("--root")] = "data/teeth3ds",
) -> None:
    """Sanity-check the on-disk Teeth3DS layout."""
    root_path = Path(root)
    if not root_path.is_dir():
        typer.echo(f"[fail] root not found: {root_path}", err=True)
        raise typer.Exit(code=1)

    obj_count = 0
    json_count = 0
    patient_ids: set[str] = set()
    upper_count = 0
    lower_count = 0

    for obj_path in root_path.rglob("*.obj"):
        obj_count += 1
        json_path = obj_path.with_suffix(".json")
        if not json_path.is_file():
            continue
        json_count += 1
        try:
            meta = json.loads(json_path.read_text())
        except Exception:
            continue
        pid = str(meta.get("id_patient") or "")
        if pid:
            patient_ids.add(pid)
        jaw = str(meta.get("jaw") or "").lower()
        if jaw == "upper":
            upper_count += 1
        elif jaw == "lower":
            lower_count += 1

    typer.echo(f"OBJ files:        {obj_count}")
    typer.echo(f"Paired with JSON: {json_count}")
    typer.echo(f"Unique patients:  {len(patient_ids)}")
    typer.echo(f"Upper jaws:       {upper_count}")
    typer.echo(f"Lower jaws:       {lower_count}")

    if obj_count == 0:
        typer.echo("\n[fail] no scans found", err=True)
        raise typer.Exit(code=1)
    if obj_count != json_count:
        typer.echo(
            f"\n[warn] {obj_count - json_count} OBJ(s) have no matching JSON",
            err=True,
        )
    typer.echo("\n[ok] Teeth3DS layout looks usable")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        typer.echo(ROOT_HINT)
        sys.exit(0)
    app()
