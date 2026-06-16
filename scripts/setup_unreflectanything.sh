#!/usr/bin/env bash
# One-time setup for UnReflectAnything highlight removal.
# Creates .venv-unreflect (separate from the shared .venv to avoid numpy/torch conflicts).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV=".venv-unreflect"

if [[ ! -d "$VENV" ]]; then
  echo "Creating $VENV ..."
  python3 -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

pip install --upgrade pip
pip install -r requirements-unreflect.txt

echo "Downloading model weights (~3 GB, cached under ~/.cache/unreflectanything/) ..."
unreflectanything download --weights

echo ""
echo "Setup complete. Activate with:"
echo "  source $VENV/bin/activate"
echo ""
echo "Run highlight removal:"
echo "  python scripts/run_unreflectanything.py run"
echo ""
echo "See UNREFLECT_WORKFLOW.md for the full workflow."
