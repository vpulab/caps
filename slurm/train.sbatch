#!/bin/bash -l
#SBATCH --job-name=caps_train
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@2700
#SBATCH --output=%x_%j.log
#SBATCH --export=NONE
# One link of a self-continuing nnU-Net training for clusters with a job time limit (start it with
# slurm/submit_chain.sh). Each link:
#  - verifies that the dataset is complete (fails fast otherwise, and the chain stops);
#  - if checkpoint_final exists: runs the end-of-training validation if it is incomplete, then exits;
#  - otherwise queues its own continuation (starts when this job ends) and resumes training (--c). 45 min before the
#    time limit Slurm signals this script, which asks the trainer to stop after the current epoch: it saves
#    checkpoint_latest and exits, and the queued link resumes from there. The chain therefore has as many links as
#    the training needs. When the training ends (or fails) the queued link is cancelled.
# A trainer without the clean-stop handler (e.g. nnUNetTrainerMRCT_mae) is simply stopped by the signal and resumes
# from its last periodic checkpoint_latest.
# Required variables: REPO, ENV (caps-synth | caps-seg), DATASET, TRAINER, PLANS.
# Optional: CONFIG (3d_fullres), FOLD (0), LOGDIR (log folder of the next links; default: submission folder),
#   MAX_LINKS (safety limit on the number of links, default 8), TIME (time limit of the next links, for tests;
#   default: the --time above), ON_FINISH (a bash script run once, by the link in which the training and its final
#   validation complete, e.g. to submit the evaluation job: jobs submitted from outside cannot depend on the right
#   link, because the links are created on the fly), LINK (set by the chain), VENV (a Python venv created on top of
#   ENV, activated after it, for trainers with extra packages, e.g. MONAI for SwinUNETR).
unset SLURM_EXPORT_ENV
set -euo pipefail
REPO=${REPO:?REPO (path of the CAPS repository) must be exported}
source "$REPO/env.sh"
conda activate "$ENV"
VENV=${VENV:-}; if [ -n "$VENV" ]; then source "$VENV/bin/activate"; fi
CONFIG=${CONFIG:-3d_fullres}; FOLD=${FOLD:-0}
LINK=${LINK:-1}; MAX_LINKS=${MAX_LINKS:-8}; TIME=${TIME:-}; ON_FINISH=${ON_FINISH:-}; LOGDIR=${LOGDIR:-${SLURM_SUBMIT_DIR:-$PWD}}
DNAME=$(python -c "from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name as f; print(f('$DATASET'))")
OUT="$nnUNet_results/$DNAME/${TRAINER}__${PLANS}__${CONFIG}/fold_${FOLD}"
[ -z "$ON_FINISH" ] || [ -f "$ON_FINISH" ] || { echo "ON_FINISH script $ON_FINISH not found"; exit 1; }
run_on_finish() {   # only after a successful training + final validation
  [ -f "$OUT/validation/summary.json" ] || { echo "final validation missing after training"; exit 1; }
  if [ -n "$ON_FINISH" ]; then
    echo "training complete: running $ON_FINISH"
    bash "$ON_FINISH" || { echo "ON_FINISH script failed"; exit 1; }
  fi
}
echo "job ${SLURM_JOB_ID:-} (link $LINK) on $(hostname), $(date) | $DNAME | $TRAINER | $PLANS | output $OUT"
nvidia-smi -L
if [ "$ENV" = caps-synth ]; then
  python "$REPO/scripts/check_translation_dataset.py" "$nnUNet_preprocessed/$DNAME" --plans "$PLANS" --quick
fi
if [ -f "$OUT/checkpoint_final.pth" ]; then
  if [ -f "$OUT/validation/summary.json" ]; then echo "training and validation already finished"; exit 0; fi
  echo "checkpoint_final found but the final validation is incomplete: running it"
  nnUNetv2_train "$DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" -p "$PLANS" --val
  run_on_finish
  echo "end $(date)"
  exit 0
fi

[ "$LINK" -le "$MAX_LINKS" ] || { echo "link $LINK exceeds MAX_LINKS=$MAX_LINKS: chain stopped"; exit 1; }
NEXT=""
if [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then   # only inside a real Slurm job (tests run this script with bash)
  NEXT=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" --partition="$SLURM_JOB_PARTITION" \
    --gres="gpu:$SLURM_JOB_PARTITION:1" ${TIME:+--time=$TIME} --job-name="$SLURM_JOB_NAME" --output="$LOGDIR/%x_%j.log" \
    --export="NONE,REPO=$REPO,ENV=$ENV,DATASET=$DATASET,TRAINER=$TRAINER,PLANS=$PLANS,CONFIG=$CONFIG,FOLD=$FOLD,LINK=$((LINK + 1)),MAX_LINKS=$MAX_LINKS,TIME=$TIME,ON_FINISH=$ON_FINISH,LOGDIR=$LOGDIR,VENV=$VENV" \
    "$REPO/slurm/train.sbatch")
  echo "next link queued: job $NEXT (starts when this job ends)"
fi

STOP_SENT=0
nnUNetv2_train "$DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" -p "$PLANS" --c &
PID=$!
trap 'STOP_SENT=1; echo "$(date) time limit near: asking the trainer to stop after the current epoch"; kill -USR1 "$PID" 2>/dev/null || true' USR1
while :; do
  set +e; wait "$PID"; rc=$?; set -e
  # a signal interrupts `wait` (status > 128) while the trainer is still running: keep waiting
  if [ "$rc" -gt 128 ] && kill -0 "$PID" 2>/dev/null; then continue; fi
  break
done
trap - USR1

if [ "$rc" = 0 ]; then
  echo "training finished $(date)"
  if [ -n "$NEXT" ]; then scancel "$NEXT"; echo "queued link $NEXT cancelled"; fi
  run_on_finish
elif [ "$rc" = 3 ] || [ "$STOP_SENT" = 1 ]; then
  echo "stopped before the time limit (exit $rc) $(date); ${NEXT:+job $NEXT continues the training}"
else
  echo "training failed with exit code $rc $(date)"
  if [ -n "$NEXT" ]; then scancel "$NEXT"; echo "queued link $NEXT cancelled"; fi
  exit "$rc"
fi
