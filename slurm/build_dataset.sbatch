#!/bin/bash -l
#SBATCH --job-name=caps_build
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
#SBATCH --export=NONE
# Build a full synthesis dataset (raw symlinks + preprocessing + targets + tumor masks) and verify it, e.g. missing T1c:
#   sbatch --export=NONE,REPO=$PWD,TARGET=t1c,DATASET_ID=601,NAME=CAPS_T1C,TEMPLATE=<model folder with plans.json> \
#       slurm/build_dataset.sbatch
# The job uses the CPU cores that come with the GPU allocation (16 on Alex); the GPU itself is not used.
unset SLURM_EXPORT_ENV
set -euo pipefail
source "${REPO:?}/env.sh"
conda activate caps-synth
echo "start $(date)"
python "$REPO/scripts/build_translation_dataset.py" --target "${TARGET:?}" --dataset_id "${DATASET_ID:?}" --name "${NAME:?}" \
    --brats_dir "$BRATS_GLI" --template_dir "${TEMPLATE:?}" \
    --splits "$REPO/splits/splits_final_brats2023_gli_1000train_251val.json" -np 16
python "$REPO/scripts/check_translation_dataset.py" "$nnUNet_preprocessed/Dataset${DATASET_ID}_${NAME}" --expect 1251
# unpack the .npz arrays to .npy here, once: trainings started at the same time on this dataset would otherwise unpack
# the same files concurrently (one job could read a .npy that the other is still writing)
python - "$nnUNet_preprocessed/Dataset${DATASET_ID}_${NAME}" <<'PY2'
import glob, os, sys
from nnunetv2.training.dataloading.utils import unpack_dataset
for cfg in sorted(glob.glob(os.path.join(sys.argv[1], '*_3d_fullres'))):
    unpack_dataset(cfg, unpack_segmentation=True, overwrite_existing=False, num_processes=16)
    npz = glob.glob(os.path.join(cfg, '*.npz'))
    missing = [f for f in npz if not (os.path.isfile(f[:-3] + 'npy') and os.path.isfile(f[:-4] + '_seg.npy'))]
    assert npz and not missing, f'{cfg}: {len(missing)} of {len(npz)} cases not unpacked'
    print(f'{cfg}: {len(npz)} cases unpacked')
PY2
du -sh "$nnUNet_preprocessed/Dataset${DATASET_ID}_${NAME}"
echo "end $(date)"
