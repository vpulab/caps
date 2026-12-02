#!/bin/bash -l
#SBATCH --job-name=caps_e2e
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
#SBATCH --chdir=/home/atuin/b180dc/b180dc63/caps_audit/e2e_logs
#SBATCH --export=NONE
# End-to-end test of the CAPS code on a small dataset (12 train / 4 val cases of the official split): build the
# dataset, train with the CAPS loss + resume, synthesize, compute image metrics, segment with the reference segmenter,
# score against the ground truth, and reproduce published masks.
# Usage: sbatch [--export=NONE,START=<step>,T=<work dir>] tests/e2e_test.sbatch   (work dir is deleted by step 0)
unset SLURM_EXPORT_ENV
set -euo pipefail
C=/home/atuin/b180dc/b180dc63/CAPS
T=${T:-/home/atuin/b180dc/b180dc63/caps_e2e_test}
B=/home/atuin/b180dc/b180dc63/BraSyn
BRATS=/home/vault/b180dc/b180dc63/BRATS/brats_gli
source /home/hpc/b180dc/b180dc63/miniconda3/etc/profile.d/conda.sh
export nnUNet_n_proc_DA=8 CAPS_SAUX_DIR=$B/nnUNet/results/singlemod
TR=nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore
nvidia-smi -L
START=${START:-0}   # first step to run (later steps reuse the outputs of earlier ones)

conda activate caps-synth
export nnUNet_raw=$T/raw nnUNet_preprocessed=$T/preprocessed nnUNet_results=$T/results
if [ $START -le 0 ]; then
  echo "=== 0. build a 16-case synthesis dataset (missing T1c) with the released Dataset501 plans"
  rm -rf $T && mkdir -p $T
  python3 - "$C/splits/splits_final_brats2023_gli_1000train_251val.json" "$T" <<'PY'
import json, sys
ref = json.load(open(sys.argv[1]))[0]
tr, va = sorted(ref['train'])[:12], sorted(ref['val'])[:4]
open(f'{sys.argv[2]}/cases.txt', 'w').write('\n'.join(tr + va) + '\n')
json.dump([{'train': tr, 'val': va}], open(f'{sys.argv[2]}/splits_test.json', 'w'), indent=1)
PY
  python $C/scripts/build_translation_dataset.py --target t1c --dataset_id 990 --name CAPSTEST_T1C --brats_dir $BRATS \
      --template_dir $B/nnUNet_translation/results/dualmod/Dataset501_BraTS_3MR-T1C/${TR}__nnResUNetPlans__3d_fullres \
      --splits $T/splits_test.json --cases $T/cases.txt -np 8
fi
VAL_CASES=$(python3 -c "import json;print(' '.join(json.load(open('$T/splits_test.json'))[0]['val']))")

if [ $START -le 1 ]; then
  echo "=== 1. CAPS training (2 epochs) + resume (1 epoch)"
  rm -rf $T/results
  python $C/tests/smoke_train.py 990 $TR
fi

if [ $START -le 2 ]; then
  echo "=== 2. synthesis with the freshly trained model"
  rm -rf $T/pred_in $T/pred_t1c && mkdir -p $T/pred_in
  for c in $VAL_CASES; do for i in 0 1 2; do ln -s $T/raw/Dataset990_CAPSTEST_T1C/imagesTr/${c}_000$i.nii.gz $T/pred_in/; done; done
  nnUNetv2_predict -d 990 -i $T/pred_in -o $T/pred_t1c -c 3d_fullres -p nnResUNetPlans -tr $TR -f 0 -chk checkpoint_final.pth
  ls $T/pred_t1c/*.nii.gz | wc -l
fi

if [ $START -le 2 ]; then
  echo "=== 2b. released CAPS T1c generator (Dataset501) through the new trainer class vs its published outputs"
  rm -rf $T/rel_in $T/rel_out && mkdir -p $T/rel_in
  for c in $(ls $B/online_validation/data-2/t1c | head -2 | sed 's/-t1c.nii.gz//'); do
    i=0; for m in t1n t2f t2w; do ln -s $B/online_validation/data-2/$m/$c-$m.nii.gz $T/rel_in/${c}_000$i.nii.gz; i=$((i+1)); done
  done
  nnUNet_results=$B/nnUNet_translation/results/dualmod nnUNetv2_predict -d Dataset501_BraTS_3MR-T1C -i $T/rel_in -o $T/rel_out \
      -c 3d_fullres -p nnResUNetPlans -tr $TR -f 0 -chk checkpoint_final.pth
  python - $T/rel_out $B/online_validation/preds/missing_t1c/t1c_pred/L1_AFP_Boundary_Dice <<'PY'
import os, sys, numpy as np, nibabel as nib
for f in sorted(x for x in os.listdir(sys.argv[1]) if x.endswith('.nii.gz')):
    x = nib.load(os.path.join(sys.argv[1], f)).get_fdata(); y = nib.load(os.path.join(sys.argv[2], f)).get_fdata()
    print(f'{f}: corr {np.corrcoef(x.ravel(), y.ravel())[0, 1]:.6f} mean|diff| {np.abs(x - y).mean():.2e}')
PY
fi

echo "=== 3. image metrics"
python $C/scripts/compute_synthesis_metrics.py --pred_dir $T/pred_t1c --real_template "$BRATS/{case}/{case}-t1c.nii.gz" \
    --out_csv $T/metrics/t1c_test.csv --ssim

echo "=== 4. segmentation with the reference segmenter + Dice vs ground truth"
conda activate caps-seg
printf "%s\n" $VAL_CASES > $T/val_cases.txt
python $C/scripts/segment_with_synthetic.py --real_template "$BRATS/{case}/{case}-{mod}.nii.gz" --synth_dir $T/pred_t1c \
    --missing t1c --model_folder $B/nnUNet/results/dualmod/Dataset100_BraSyn_1251patients_4MRI_seg/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres \
    --work_dir $T/seg_work --output_dir $T/seg_pred --cases $T/val_cases.txt
python $C/tests/region_dice.py $T/seg_pred "$BRATS/{case}/{case}-seg.nii.gz"

echo "=== 5. reproduce published masks (3 official validation cases, kept CAPS synthetic T1c)"
head -3 <(ls $B/online_validation/preds/missing_t1c/t1c_pred/L1_AFP_Boundary_Dice | sed 's/.nii.gz//') > $T/off_cases.txt
for pair in "reference:Dataset100_BraSyn_1251patients_4MRI_seg/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres:L1_AFP_Boundary_Dice_nnUNetResEncUNetM" \
            "S701_synth50:Dataset701_Synthetic_T1c_samples_from_scratch_no_cropping/nnUNetTrainerSynth50_T1c__nnUNetResEncUNetMPlans__3d_fullres:L1_AFP_Boundary_Dice_nnUNetResEncUNetM_701_Synth50"; do
  IFS=: read name model kept <<< "$pair"
  python $C/scripts/segment_with_synthetic.py --real_template "$B/online_validation/data-2/{mod}/{case}-{mod}.nii.gz" \
      --synth_dir $B/online_validation/preds/missing_t1c/t1c_pred/L1_AFP_Boundary_Dice --missing t1c \
      --model_folder $B/nnUNet/results/dualmod/$model --checkpoint checkpoint_final.pth \
      --work_dir $T/repro_work_$name --output_dir $T/repro_$name --cases $T/off_cases.txt
  echo "--- $name (checkpoint_final) vs published masks $kept"
  python $C/tests/compare_masks.py $T/repro_$name $B/online_validation/preds/missing_t1c/seg_pred/$kept
done
echo "E2E_DONE"
