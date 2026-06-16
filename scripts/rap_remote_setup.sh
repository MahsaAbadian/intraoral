#!/usr/bin/env bash
#
# One-shot RAP (https://github.com/PRBonn/RAP) setup for a Linux + NVIDIA GPU
# box, using a plain Python venv (no conda).
#
# Tested target: Ubuntu 22.04 with Python 3.10 + CUDA 12.x (e.g. a Jetstream2
# GPU instance).
#
# ---------------------------------------------------------------------------
# Usage (from your local Mac):
#
#   # 1. Copy this script to the remote machine
#   scp scripts/rap_remote_setup.sh exouser@<host>:~/rap_remote_setup.sh
#
#   # 2. SSH in and run it
#   ssh exouser@<host>
#   bash ~/rap_remote_setup.sh
#
#   # 3. After it finishes, copy your point clouds over (from your Mac):
#   ssh exouser@<host> 'mkdir -p ~/rap_inputs'
#   scp outputs/vggt_omega_run/reconstruction/teeth_points.ply \
#       exouser@<host>:~/rap_inputs/vggt.ply
#   scp outputs/depth_anything_v3_run/reconstruction/teeth_points.ply \
#       exouser@<host>:~/rap_inputs/da3.ply
#
#   # 4. SSH back in (with port forwarding for the Gradio UI) and run RAP
#   ssh -L 7860:localhost:7860 exouser@<host>
#   cd ~/RAP && source .venv-rap/bin/activate && python app.py
#   # then open http://localhost:7860 in your local Mac browser
# ---------------------------------------------------------------------------

set -euo pipefail

RAP_DIR="${RAP_DIR:-$HOME/RAP}"
VENV_DIR="${VENV_DIR:-$RAP_DIR/.venv-rap}"

echo "==> [1/7] Sanity checks"

# Pick a Python 3.10 interpreter
if command -v python3.10 >/dev/null 2>&1; then
    PYTHON_BIN="python3.10"
elif python3 --version 2>/dev/null | grep -qE '3\.10\.'; then
    PYTHON_BIN="python3"
else
    echo "ERROR: python3.10 not found. RAP wheels (pytorch3d, flash-attn) are"
    echo "       cp310-only. Install it first, e.g.:"
    echo "         sudo apt-get update && sudo apt-get install -y python3.10 python3.10-venv"
    exit 1
fi
echo "    Using $($PYTHON_BIN --version)"

# NVIDIA driver
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "WARNING: nvidia-smi not found. RAP needs an NVIDIA GPU + CUDA driver."
    echo "         Install will most likely fail on the CUDA wheels."
else
    echo "    GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
fi

# apt prerequisites
NEED_APT=()
for cmd in wget unzip git; do
    command -v "$cmd" >/dev/null 2>&1 || NEED_APT+=("$cmd")
done
if ! $PYTHON_BIN -m venv --help >/dev/null 2>&1; then
    NEED_APT+=("python3.10-venv")
fi
if [ ${#NEED_APT[@]} -gt 0 ]; then
    echo "    Installing missing system packages: ${NEED_APT[*]}"
    sudo apt-get update -qq
    sudo apt-get install -y "${NEED_APT[@]}"
fi

echo "==> [2/7] Cloning RAP into $RAP_DIR"
if [ ! -d "$RAP_DIR" ]; then
    git clone https://github.com/PRBonn/RAP.git "$RAP_DIR"
else
    echo "    $RAP_DIR already exists; skipping clone."
fi
cd "$RAP_DIR"

echo "==> [3/7] Creating venv at $VENV_DIR"
if [ ! -d "$VENV_DIR" ]; then
    $PYTHON_BIN -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip setuptools wheel

echo "==> [4/7] Installing PyTorch 2.5.1 (CUDA 12.4)"
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

echo "==> [5/7] Installing the rest of RAP's pip deps (mirrors scripts/install.sh)"
pip install diffusers==0.33.0 ninja
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
pip install https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install trimesh==4.6.4 lightning==2.5.2 torchmetrics==1.6.3
pip install git+https://github.com/KellerJordan/Muon
pip install --ignore-installed -r requirements_other.txt

echo "==> [6/7] Downloading RAP weights + demo data"
bash ./scripts/download_weights_and_demo_data.sh

echo "==> [7/7] Done."
echo ""
echo "=============================================================="
echo " RAP is installed at:  $RAP_DIR"
echo " Activate venv with:   source $VENV_DIR/bin/activate"
echo "=============================================================="
echo ""
echo "Next steps (from your local Mac):"
echo ""
echo "  ssh exouser@<host> 'mkdir -p ~/rap_inputs'"
echo "  scp outputs/vggt_omega_run/reconstruction/teeth_points.ply \\"
echo "      exouser@<host>:~/rap_inputs/vggt.ply"
echo "  scp outputs/depth_anything_v3_run/reconstruction/teeth_points.ply \\"
echo "      exouser@<host>:~/rap_inputs/da3.ply"
echo ""
echo "Then SSH back in with port forwarding and launch the demo:"
echo ""
echo "  ssh -L 7860:localhost:7860 exouser@<host>"
echo "  cd $RAP_DIR && source .venv-rap/bin/activate && python app.py"
echo ""
echo "Open http://localhost:7860 in your Mac browser and upload the two PLYs."
