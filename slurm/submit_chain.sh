#!/usr/bin/env bash
# Start a self-continuing nnU-Net training (slurm/train.sbatch): only the first link is submitted here; every link
# stops cleanly before the job time limit and queues the next one, until the training and its final validation end.
# Example (tumor-weighted L1 generator for missing T1c on A100, after a dataset-building job):
#   AFTER=<build job id> PARTITION=a100 ENV=caps-synth DATASET=601 TRAINER=nnUNetTrainerMRCT_L1_TumorL1 \
#   PLANS=nnResUNetPlans bash slurm/submit_chain.sh
# Optional: AFTER=<job id> (the first link waits until it finishes successfully and is cancelled if it fails),
# PARTITION (a40 default, a100), LOGDIR (default: current directory), MAX_LINKS (safety limit, default 8),
# TIME (job time limit, for tests; default 24:00:00 from train.sbatch), CONFIG (3d_fullres), FOLD (0).
# VENV (Python venv activated on top of ENV, for trainers with extra packages, e.g. MONAI for SwinUNETR).
# ON_FINISH (bash script run once when the training and its final validation are complete, e.g. a script that
# submits slurm/evaluate_generator.sbatch).
# To stop a running training cleanly (it saves checkpoint_latest; the queued link then resumes it):
#   scancel --signal=USR1 --batch <job id>      (to stop it for good, also scancel the queued link)
set -euo pipefail
: "${ENV:?}" "${DATASET:?}" "${TRAINER:?}" "${PLANS:?}"
if [ -n "${ON_FINISH:-}" ]; then ON_FINISH=$(cd "$(dirname "$ON_FINISH")" && pwd)/$(basename "$ON_FINISH"); [ -f "$ON_FINISH" ] || { echo "ON_FINISH script not found"; exit 1; }; fi
HERE=$(cd "$(dirname "$0")" && pwd)
PARTITION=${PARTITION:-a40}
LOGDIR=$(mkdir -p "${LOGDIR:-$PWD}" && cd "${LOGDIR:-$PWD}" && pwd)
VARS="NONE,REPO=$(dirname "$HERE"),ENV=$ENV,DATASET=$DATASET,TRAINER=$TRAINER,PLANS=$PLANS,CONFIG=${CONFIG:-3d_fullres},FOLD=${FOLD:-0},LINK=1,MAX_LINKS=${MAX_LINKS:-8},TIME=${TIME:-},ON_FINISH=${ON_FINISH:-},LOGDIR=$LOGDIR,VENV=${VENV:-}"
DEP=()
if [ -n "${AFTER:-}" ]; then DEP=(--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes); fi
JOB=$(sbatch --parsable --export="$VARS" --partition="$PARTITION" --gres="gpu:$PARTITION:1" ${TIME:+--time=$TIME} \
  --output="$LOGDIR/%x_%j.log" "${DEP[@]}" "$HERE/train.sbatch")
echo "first link: job $JOB ($PARTITION${AFTER:+, after job $AFTER}); next links are queued automatically"
