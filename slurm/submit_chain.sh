#!/usr/bin/env bash
# Submit N chained 24 h jobs for one nnU-Net training (each job starts when the previous one ends, for any reason).
# Example (CAPS generator for T1c, ~76-82 GPU-h -> 4 links):
#   ENV=caps-synth DATASET=601 TRAINER=nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore \
#   PLANS=nnResUNetPlans bash slurm/submit_chain.sh 4
set -euo pipefail
N=${1:?number of chained jobs}
: "${ENV:?}" "${DATASET:?}" "${TRAINER:?}" "${PLANS:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
VARS="NONE,REPO=$(dirname "$HERE"),ENV=$ENV,DATASET=$DATASET,TRAINER=$TRAINER,PLANS=$PLANS,CONFIG=${CONFIG:-3d_fullres},FOLD=${FOLD:-0}"
dep=""
for i in $(seq 1 "$N"); do
  jid=$(sbatch --parsable --export="$VARS" ${dep:+--dependency=afterany:$dep} "$HERE/train.sbatch")
  echo "link $i: job $jid"
  dep=$jid
done
