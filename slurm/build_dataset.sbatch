#!/bin/bash -l
#SBATCH --job-name=caps_build
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
#SBATCH --export=NONE
# Build a full synthesis dataset (raw symlinks + preprocessing + targets + tumor masks) and verify it, e.g. missing T1c:
#   sbatch --export=NONE,REPO=$PWD,TARGET=t1c,DATASET_ID=601,DS_NAME=CAPS_T1C,TEMPLATE=<model folder with plans.json> \
#       slurm/build_dataset.sbatch
# Optional: CHECK_ONLY=1 (dataset already built: only the checks), CHECK_MODEL=<released generator folder of the same target> (tests/check_synthesis_dataset.py, GPU).
# DS_NAME, not NAME: the login profile of the cluster (bash -l) overwrites NAME with the OS name (AlmaLinux).
# The job uses the CPU cores that come with the GPU allocation (16 on Alex); the GPU itself is not used.
unset SLURM_EXPORT_ENV
set -euo pipefail
source "${REPO:?}/env.sh"
conda activate caps-synth
echo "start $(date)"
if [ "${CHECK_ONLY:-0}" != 1 ]; then
python "$REPO/scripts/build_translation_dataset.py" --target "${TARGET:?}" --dataset_id "${DATASET_ID:?}" --name "${DS_NAME:?}" \
    --brats_dir "$BRATS_GLI" --template_dir "${TEMPLATE:?}" \
    --splits "$REPO/splits/splits_final_brats2023_gli_1000train_251val.json" -np 16
fi
python "$REPO/scripts/check_translation_dataset.py" "$nnUNet_preprocessed/Dataset${DATASET_ID}_${DS_NAME}" --expect 1251
# optional: coherence with a released generator of the same target (inputs = inference preprocessing, targets = real
# target, the released model predicts the targets, tumour mask aligned, same validation split); fails the job if not
if [ -n "${CHECK_MODEL:-}" ]; then
  python "$REPO/tests/check_synthesis_dataset.py" "$nnUNet_preprocessed/Dataset${DATASET_ID}_${DS_NAME}" \
      "$nnUNet_raw/Dataset${DATASET_ID}_${DS_NAME}" "$CHECK_MODEL" "$TARGET" "$BRATS_GLI" 8
fi
# build_translation_dataset.py (finalize) already unpacks every case to .npy (from a .py file: nnU-Net unpacks with
# 'spawn' worker processes, which cannot re-import code read from stdin or run in a notebook) and the check above
# verifies <case>.npy / _seg.npy / _mask.npy for all cases; the trainers' own unpacking never overwrites existing
# files, so trainings started together on this dataset do not race.
du -sh "$nnUNet_preprocessed/Dataset${DATASET_ID}_${DS_NAME}"
echo "end $(date)"
