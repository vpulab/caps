#!/bin/bash -l
#SBATCH --job-name=caps_eval
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
#SBATCH --export=NONE
# Evaluation of a trained synthesis generator, after its training (and end-of-training validation) has finished:
#  1. image metrics on the internal validation split (fold-0 val cases, predictions written by nnU-Net at the end
#     of training in fold_0/validation) against the real target sequence;
#  2. synthesis of the missing sequence for the official BraTS validation cases + image metrics;
#  3. segmentation of 3 real + 1 synthetic sequences with the reference segmenter (checkpoint_best, as in the paper);
#  4. checks of the masks and a flat zip containing only the masks, ready for Synapse.
# Required: REPO, DATASET, TRAINER, PLANS, TARGET (t1n|t1c|t2w|t2f), EVAL_NAME (label of this run; not NAME,
# which the login profile of the cluster overwrites with the OS name), VAL_DIR (official
# validation images, <VAL_DIR>/<mod>/<case>-<mod>.nii.gz), SEG_MODEL (segmenter results folder).
# Optional: N_VAL (only the first N official cases, for tests), SEG_CHECKPOINT (checkpoint_best.pth), VENV (a Python
# venv on top of caps-synth for generators with extra packages, e.g. MONAI for SwinUNETR; synthesis steps only).
unset SLURM_EXPORT_ENV
set -euo pipefail
source "${REPO:?}/env.sh"
: "${DATASET:?}" "${TRAINER:?}" "${PLANS:?}" "${TARGET:?}" "${EVAL_NAME:?}" "${VAL_DIR:?}" "${SEG_MODEL:?}"
SEG_CHECKPOINT=${SEG_CHECKPOINT:-checkpoint_best.pth}
OUT=$CAPS_DATA/evaluation/$EVAL_NAME; WORK=${TMPDIR:-/tmp}/caps_eval_$EVAL_NAME
mkdir -p "$OUT" "$WORK"
echo "start $(date) on $(hostname) | output $OUT"
conda activate caps-synth
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
DNAME=$(python -c "from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name as f; print(f('$DATASET'))")
MODEL=$nnUNet_results/$DNAME/${TRAINER}__${PLANS}__3d_fullres
for f in "$MODEL/fold_0/checkpoint_final.pth" "$MODEL/fold_0/validation/summary.json"; do
  [ -f "$f" ] || { echo "missing $f: training or its final validation is not finished"; exit 1; }
done

echo "=== 1. internal validation split: image metrics"
N_INT=$(python -c "import json;print(len(json.load(open('$nnUNet_preprocessed/$DNAME/splits_final.json'))[0]['val']))")
N_PRED=$(find "$MODEL/fold_0/validation" -maxdepth 1 -name "*.nii.gz" | wc -l)
[ "$N_PRED" = "$N_INT" ] || { echo "validation has $N_PRED predictions, split has $N_INT val cases"; exit 1; }
python "$REPO/scripts/compute_synthesis_metrics.py" --pred_dir "$MODEL/fold_0/validation" \
    --real_template "$BRATS_GLI/{case}/{case}-$TARGET.nii.gz" --out_csv "$OUT/internal_val/metrics_$TARGET.csv" --ssim | tail -8

echo "=== 2. official validation: synthesis"
CASES=$(ls "$VAL_DIR/$TARGET" | sed "s/-$TARGET.nii.gz//" | sort | awk -v n="${N_VAL:-100000}" 'NR <= n')
N_OFF=$(echo "$CASES" | wc -l)
mkdir -p "$WORK/in"
for c in $CASES; do
  i=0
  for m in $(printf '%s\n' t1c t1n t2f t2w | grep -vx "$TARGET"); do   # alphabetical order of the available sequences
    ln -sf "$VAL_DIR/$m/$c-$m.nii.gz" "$WORK/in/${c}_000$i.nii.gz"; i=$((i + 1))
  done
done
nnUNetv2_predict -d "$DATASET" -i "$WORK/in" -o "$OUT/official_val/synthetic_$TARGET" -c 3d_fullres -p "$PLANS" \
    -tr "$TRAINER" -f 0 -chk checkpoint_final.pth > "$WORK/predict.log" 2>&1 || { tail -30 "$WORK/predict.log"; exit 1; }
N_SYN=$(find "$OUT/official_val/synthetic_$TARGET" -maxdepth 1 -name "*.nii.gz" | wc -l)
[ "$N_SYN" = "$N_OFF" ] || { echo "$N_SYN synthetic volumes for $N_OFF cases"; exit 1; }
python "$REPO/scripts/compute_synthesis_metrics.py" --pred_dir "$OUT/official_val/synthetic_$TARGET" \
    --real_template "$VAL_DIR/$TARGET/{case}-$TARGET.nii.gz" --out_csv "$OUT/official_val/metrics_$TARGET.csv" --ssim | tail -8

echo "=== 3. official validation: segmentation of 3 real + 1 synthetic (${SEG_CHECKPOINT})"
if [ -n "${VENV:-}" ]; then deactivate; fi
conda activate caps-seg
echo "$CASES" > "$WORK/cases.txt"
python "$REPO/scripts/segment_with_synthetic.py" --real_template "$VAL_DIR/{mod}/{case}-{mod}.nii.gz" \
    --synth_dir "$OUT/official_val/synthetic_$TARGET" --missing "$TARGET" --model_folder "$SEG_MODEL" \
    --checkpoint "$SEG_CHECKPOINT" --work_dir "$WORK/seg_input" --output_dir "$OUT/official_val/segmentation" \
    --cases "$WORK/cases.txt" > "$WORK/segment.log" 2>&1 || { tail -30 "$WORK/segment.log"; exit 1; }
# nnU-Net also writes dataset.json, plans.json and predict_from_raw_data_args.json next to the masks: keep them
# apart, so that the mask folder (and the zip) holds only <case>.nii.gz
mkdir -p "$OUT/official_val/nnunet_info"
for j in dataset.json plans.json predict_from_raw_data_args.json; do
  if [ -f "$OUT/official_val/segmentation/$j" ]; then
    mv "$OUT/official_val/segmentation/$j" "$OUT/official_val/nnunet_info/segmentation_$j"
  fi
done

echo "=== 4. checks and Synapse zip"
python "$REPO/scripts/check_segmentations.py" "$OUT/official_val/segmentation" "$WORK/cases.txt" \
    "$VAL_DIR/t1n/{case}-t1n.nii.gz"
ZIP=$OUT/synapse_${EVAL_NAME}_${N_OFF}cases.zip
python "$REPO/scripts/make_synapse_zip.py" "$OUT/official_val/segmentation" "$ZIP" "$N_OFF"
rm -rf "$WORK"
echo "EVALUATION_DONE $(date)"
