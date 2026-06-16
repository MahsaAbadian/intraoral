#!/usr/bin/env bash
# Consolidated cluster setup — ONE shared venv (.venv) for every method:
#
#   VGGT-Omega · gsplat/3DGS · Depth Anything 3 · MASt3R · MASt3R-SLAM ·
#   CUT3R · Endo3R
#
# All methods share the same pinned torch==2.5.1+cu121 wheel (see
# constraints.txt), so there is exactly one ~6 GB CUDA torch install on disk
# instead of one per method.
#
# Deliberately NOT in this venv (real dependency conflicts):
#   - UnReflectAnything  -> .venv-unreflect       (bash scripts/setup_unreflectanything.sh)
#   - RAP                -> ~/RAP/.venv-rap       (bash scripts/rap_remote_setup.sh)
#
# Usage:
#   bash scripts/setup_cluster.sh base                 # venv + torch + repo deps (always run first)
#   bash scripts/setup_cluster.sh gsplat vggt          # add only what you need
#   bash scripts/setup_cluster.sh all                  # everything
#
# Components: base gsplat vggt da3 mast3r mast3r-slam cut3r endo3r all
#
# Re-running is safe: clones, checkpoint downloads and kernel builds are
# skipped when already present.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV=".venv"
CONSTRAINTS="$ROOT/constraints.txt"
PIP_C=(-c "$CONSTRAINTS")

# ── helpers ───────────────────────────────────────────────────────────────────

have_cuda() {
  python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null
}

find_cuda_home() {
  if [[ -n "${CUDA_HOME:-}" ]]; then return 0; fi
  for c in /usr/local/cuda /usr/local/cuda-12* /usr/local/cuda-11* /usr/lib/cuda /opt/cuda; do
    if [[ -x "$c/bin/nvcc" ]]; then
      export CUDA_HOME="$c"
      return 0
    fi
  done
  if command -v nvcc >/dev/null 2>&1; then
    CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    export CUDA_HOME
    return 0
  fi
  return 1
}

build_rope_kernel() {
  # CroCo RoPE CUDA kernel (used by mast3r / cut3r / endo3r). $1 = curope dir.
  local dir="$1"
  if ! have_cuda; then
    echo "CUDA not available — skipping RoPE kernel build in $dir"
    return 0
  fi
  if compgen -G "$dir/*.so" >/dev/null; then
    echo "RoPE kernel already built in $dir"
    return 0
  fi
  echo "Building RoPE CUDA kernel in $dir ..."
  pushd "$dir" >/dev/null
  python setup.py build_ext --inplace
  popd >/dev/null
}

# ── components ────────────────────────────────────────────────────────────────

setup_base() {
  if [[ ! -d "$VENV" ]]; then
    echo "Creating $VENV ..."
    python3 -m venv "$VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"

  pip install --upgrade pip setuptools wheel

  # Pinned cu121 torch FIRST — every later install is held to it by constraints.txt.
  pip install "${PIP_C[@]}" torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121

  pip install "${PIP_C[@]}" -r requirements.txt
  pip install "${PIP_C[@]}" gdown   # Google Drive checkpoint downloads (cut3r/endo3r)
  # MASt3R / CUT3R / Endo3R all import roma; install in base so a partial
  # setup (e.g. base + da3 only) doesn't break when you later run run_mast3r.py.
  pip install "${PIP_C[@]}" roma

  python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
}

setup_vggt() {
  pip install "${PIP_C[@]}" "git+https://github.com/facebookresearch/vggt-omega.git"
  echo "NOTE: the VGGT checkpoint is gated — rsync checkpoints/vggt_omega_1b_512.pt from your Mac."
}

setup_gsplat() {
  # gsplat compiles CUDA extensions against the active torch at install time.
  if find_cuda_home; then
    echo "CUDA_HOME: $CUDA_HOME"
    pip install "${PIP_C[@]}" --no-build-isolation gsplat
  else
    echo "WARNING: nvcc not found — installing gsplat anyway; its CUDA extension may be disabled."
    echo "         See GSPLAT_WORKFLOW.md §2c (install nvidia-cuda-toolkit, export CUDA_HOME, reinstall)."
    pip install "${PIP_C[@]}" gsplat
  fi
  pip install "${PIP_C[@]}" viser lpips
}

setup_da3() {
  # xformers 0.0.28.post3 is the build matching torch 2.5.1.
  pip install "${PIP_C[@]}" xformers==0.0.28.post3 \
    --index-url https://download.pytorch.org/whl/cu121
  pip install "${PIP_C[@]}" depth-anything-3
}

setup_mast3r() {
  local M="third_party/mast3r"
  if [[ ! -d "$M" ]]; then
    echo "Cloning MASt3R into $M ..."
    git clone --recursive https://github.com/naver/mast3r "$M"
  fi
  pip install "${PIP_C[@]}" -r "$M/dust3r/requirements.txt"
  pip install "${PIP_C[@]}" -r "$M/requirements.txt"
  pip install "${PIP_C[@]}" roma   # idempotent; also installed by setup_base
  build_rope_kernel "$M/dust3r/croco/models/curope"

  python - <<'EOF'
import sys
sys.path.insert(0, "third_party/mast3r")
sys.path.insert(0, "third_party/mast3r/dust3r")
import roma
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
print("MASt3R OK (roma + sparse_global_alignment)")
EOF
}

setup_cut3r() {
  local CUT3R="third_party/cut3r"
  if [[ ! -d "$CUT3R" ]]; then
    echo "Cloning CUT3R into $CUT3R ..."
    git clone https://github.com/CUT3R/CUT3R.git "$CUT3R"
  fi
  # CUT3R's requirements (numpy/opencv/roma/trimesh/...). gradio/viser pulled
  # too — harmless for headless use. transformers stays at 4.49.0 via constraints.
  pip install "${PIP_C[@]}" -r "$CUT3R/requirements.txt"

  # Checkpoint (~1-2 GB) into third_party/cut3r/src/
  pushd "$CUT3R/src" >/dev/null
  if [[ ! -f cut3r_512_dpt_4_64.pth ]]; then
    echo "Downloading cut3r_512_dpt_4_64.pth (final 512+DPT checkpoint) ..."
    gdown --fuzzy "https://drive.google.com/file/d/1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD/view?usp=drive_link"
  fi
  popd >/dev/null

  build_rope_kernel "$CUT3R/src/croco/models/curope"
}

setup_endo3r() {
  local ENDO3R="third_party/endo3r"
  if [[ ! -d "$ENDO3R" ]]; then
    echo "Cloning Endo3R into $ENDO3R ..."
    git clone https://github.com/wrld/Endo3R.git "$ENDO3R"
  fi
  pip install "${PIP_C[@]}" -r "$ENDO3R/requirements.txt"

  mkdir -p "$ENDO3R/checkpoints"
  pushd "$ENDO3R/checkpoints" >/dev/null
  if [[ ! -f endo3r.pth ]]; then
    echo "Downloading endo3r.pth (Google Drive) ..."
    gdown "https://drive.google.com/uc?id=11hbBHEqBWes4oK2e8OeNi2RM-QtzhKE0"
  fi
  if [[ ! -f DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth ]]; then
    echo "Downloading DUSt3R base checkpoint ..."
    wget https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
  fi
  popd >/dev/null

  build_rope_kernel "$ENDO3R/croco/models/curope"
}

setup_mast3r_slam() {
  local MS="third_party/mast3r-slam"

  # nvcc is a hard requirement: lietorch + the SLAM backend are compiled CUDA
  # extensions with no CPU fallback.
  if ! find_cuda_home; then
    echo "ERROR: nvcc / CUDA_HOME not found — MASt3R-SLAM cannot be built."
    echo "On Jetstream2 (Ubuntu 22.04):"
    echo "  wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"
    echo "  sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update"
    echo "  sudo apt-get install -y cuda-toolkit-12-1"
    echo "  export CUDA_HOME=/usr/local/cuda-12.1"
    return 1
  fi
  echo "CUDA_HOME: $CUDA_HOME"
  "$CUDA_HOME/bin/nvcc" --version | tail -1

  if [[ ! -d "$MS" ]]; then
    echo "Cloning MASt3R-SLAM into $MS ..."
    git clone https://github.com/rmurai0610/MASt3R-SLAM.git "$MS"
  fi
  pushd "$MS" >/dev/null
  # Only the submodules needed headless: mast3r (model) and eigen (backend build).
  # thirdparty/in3d/pyimgui needs git-lfs and is GUI-only — skipped.
  git submodule update --init --recursive thirdparty/mast3r thirdparty/eigen

  # Headless patch: make the GUI import optional in main.py.
  python3 - <<'EOF'
from pathlib import Path

main_py = Path("main.py")
src = main_py.read_text()
old = "from mast3r_slam.visualization import WindowMsg, run_visualization\n"
if "Patched for headless cluster use" not in src and old in src:
    new = (
        "# Patched for headless cluster use: the GUI stack (imgui / moderngl / in3d)\n"
        "# is optional. With --no-viz only the WindowMsg dataclass is needed.\n"
        "try:\n"
        "    from mast3r_slam.visualization import WindowMsg, run_visualization\n"
        "except ImportError:\n"
        "    import dataclasses\n"
        "\n"
        "    @dataclasses.dataclass\n"
        "    class WindowMsg:\n"
        "        is_terminated: bool = False\n"
        "        is_paused: bool = False\n"
        "        next: bool = False\n"
        "        C_conf_threshold: float = 1.5\n"
        "\n"
        "    run_visualization = None\n"
    )
    main_py.write_text(src.replace(old, new))
    print("Patched main.py for headless use.")
else:
    print("main.py already patched.")
EOF
  popd >/dev/null

  pip install "${PIP_C[@]}" -e "$MS/thirdparty/mast3r"
  # NOTE: builds lietorch (from git) + mast3r_slam_backends — takes ~10-20 min.
  pip install "${PIP_C[@]}" --no-build-isolation -e "$MS"

  # Checkpoints (~2.5 GB)
  mkdir -p "$MS/checkpoints"
  local BASE_URL="https://download.europe.naverlabs.com/ComputerVision/MASt3R"
  local f
  for f in \
    MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth \
    MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth \
    MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl; do
    if [[ ! -f "$MS/checkpoints/$f" ]]; then
      wget "$BASE_URL/$f" -P "$MS/checkpoints/"
    fi
  done

  python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available"
import lietorch
import mast3r_slam_backends
print("CUDA OK:", torch.cuda.get_device_name(0))
print("lietorch + mast3r_slam_backends import OK")
EOF
}

# ── dispatch ──────────────────────────────────────────────────────────────────

COMPONENTS=("$@")
if [[ ${#COMPONENTS[@]} -eq 0 ]]; then
  COMPONENTS=(base)
fi
if [[ " ${COMPONENTS[*]} " == *" all "* ]]; then
  COMPONENTS=(base vggt gsplat da3 mast3r cut3r endo3r mast3r-slam)
fi

# base always runs first (and is implied by any other component).
setup_base
for comp in "${COMPONENTS[@]}"; do
  case "$comp" in
    base)        ;;  # already done
    vggt)        echo "── vggt ──";        setup_vggt ;;
    gsplat)      echo "── gsplat ──";      setup_gsplat ;;
    da3)         echo "── da3 ──";         setup_da3 ;;
    mast3r)      echo "── mast3r ──";      setup_mast3r ;;
    cut3r)       echo "── cut3r ──";       setup_cut3r ;;
    endo3r)      echo "── endo3r ──";      setup_endo3r ;;
    mast3r-slam) echo "── mast3r-slam ──"; setup_mast3r_slam ;;
    *)
      echo "Unknown component: $comp"
      echo "Valid: base gsplat vggt da3 mast3r mast3r-slam cut3r endo3r all"
      exit 1
      ;;
  esac
done

# Re-assert the pins in case any third-party requirements file fought them.
pip install "${PIP_C[@]}" torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install "${PIP_C[@]}" "transformers==4.49.0"
pip install "${PIP_C[@]}" roma

echo ""
echo "Setup complete. ONE venv for everything:"
echo "  source .venv/bin/activate"
echo ""
echo "Separate venvs only for genuine conflicts:"
echo "  UnReflectAnything: bash scripts/setup_unreflectanything.sh  (.venv-unreflect)"
echo "  RAP:               bash scripts/rap_remote_setup.sh         (~/RAP/.venv-rap)"
