#!/usr/bin/env bash
# Create the two CAPS environments (tested on NHR@FAU Alex, A40/A100, 2026-12).
#   caps-synth : synthesis (nnUNet_translation fork, editable install of ../nnUNet_translation)
#   caps-seg   : segmentation (stock nnunetv2 2.6.4 + the custom trainers in ../segmentation)
# Usage: bash environments/create_envs.sh [synth|seg|all]
# Optional: ENV_DIR=<folder> creates the environments as <folder>/caps-synth and <folder>/caps-seg (conda -p)
# instead of named environments in the default conda location.
# Run the two builds one after the other (parallel conda creates can corrupt the package cache). On clusters whose
# login nodes kill long processes, run this script inside a compute job.
set -euo pipefail
WHICH=${1:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
command -v conda >/dev/null || { echo "conda not found: load/activate conda first"; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
target() { if [[ -n ${ENV_DIR:-} ]]; then echo "-p $ENV_DIR/$1"; else echo "-n $1"; fi; }

if [[ $WHICH == synth || $WHICH == all ]]; then
  conda create -y $(target caps-synth) python=3.10
  conda activate ${ENV_DIR:+$ENV_DIR/}caps-synth
  [[ $(basename "${CONDA_PREFIX:-}") == caps-synth ]] || { echo "activation failed"; exit 1; }
  pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118
  pip install --no-cache-dir -r "$HERE/requirements_synthesis.txt"
  pip install --no-cache-dir --no-deps -e "$REPO/nnUNet_translation"
  pip install --no-cache-dir pytest
  conda deactivate
fi

if [[ $WHICH == seg || $WHICH == all ]]; then
  conda create -y $(target caps-seg) python=3.12
  conda activate ${ENV_DIR:+$ENV_DIR/}caps-seg
  [[ $(basename "${CONDA_PREFIX:-}") == caps-seg ]] || { echo "activation failed"; exit 1; }
  pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
  pip install --no-cache-dir -r "$HERE/requirements_segmentation.txt"
  pip install --no-cache-dir --no-deps nnunetv2==2.6.4
  bash "$REPO/segmentation/install_custom_trainers.sh"
  conda deactivate
fi
echo "done"
