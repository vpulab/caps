#!/bin/bash -l
#SBATCH --job-name=caps_train
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
#SBATCH --export=NONE
# One link of a chained nnU-Net training (see slurm/submit_chain.sh). Always resumes from checkpoint_latest (--c)
# and exits immediately if the training already finished.
# Required variables: REPO, ENV (caps-synth | caps-seg), DATASET, TRAINER, PLANS; optional: CONFIG (3d_fullres), FOLD (0)
unset SLURM_EXPORT_ENV
set -euo pipefail
REPO=${REPO:?REPO (path of the CAPS repository) must be exported}
source "$REPO/env.sh"
conda activate "$ENV"
CONFIG=${CONFIG:-3d_fullres}; FOLD=${FOLD:-0}
DNAME=$(python -c "from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name as f; print(f('$DATASET'))")
OUT="$nnUNet_results/$DNAME/${TRAINER}__${PLANS}__${CONFIG}/fold_${FOLD}"
if [ -f "$OUT/checkpoint_final.pth" ]; then echo "training already finished: $OUT"; exit 0; fi
nvidia-smi -L
nnUNetv2_train "$DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" -p "$PLANS" --c
