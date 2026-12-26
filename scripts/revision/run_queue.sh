#!/usr/bin/env bash
# Run the jobs of a job list N at a time on one GPU, in the listed order.
#
#   bash scripts/revision/run_queue.sh scripts/revision/jobs_train.txt          # N=2
#   N=3 bash scripts/revision/run_queue.sh scripts/revision/jobs_train.txt
#   GPU=1 bash scripts/revision/run_queue.sh ...                                 # another GPU
#
# Start it inside tmux or screen, or with nohup, so it survives the ssh session:
#   tmux new -s rev 'bash scripts/revision/run_queue.sh scripts/revision/jobs_train.txt'
#
# Re-running the same command after a crash or reboot resumes: finished jobs are skipped,
# interrupted ones continue from their last checkpoint. A failed job does not stop the queue;
# the summary at the end lists it, and its log is in $PG_LOGS.
# Progress at any time: bash scripts/revision/status.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/revision/env.sh

LIST=${1:?usage: run_queue.sh <job list>}
N=${N:-2}
export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
# data-augmentation workers per job: share the CPU cores between the N jobs (nnU-Net default 12)
if [[ -z "${nnUNet_n_proc_DA:-}" ]]; then
  cores=$(nproc 2>/dev/null || echo 12)
  export nnUNet_n_proc_DA=$(( cores / N > 12 ? 12 : (cores / N < 2 ? 2 : cores / N) ))
fi
mkdir -p "${PG_LOGS}"
QLOG="${PG_LOGS}/queue_$(date +%Y%m%d_%H%M%S).log"
echo "jobs from ${LIST}, ${N} in parallel on GPU ${CUDA_VISIBLE_DEVICES}, nnUNet_n_proc_DA=${nnUNet_n_proc_DA}" | tee "${QLOG}"
echo "results: ${PG_RESULTS}   predictions: ${PG_PRED_ROOT}   logs: ${PG_LOGS}" | tee -a "${QLOG}"

grep -v '^\s*#' "${LIST}" | grep -v '^\s*$' \
  | xargs -P "${N}" -L 1 bash scripts/revision/job.sh 2>&1 | tee -a "${QLOG}"

echo "== summary" | tee -a "${QLOG}"
grep -c " DONE " "${QLOG}" | sed 's/^/done: /' | tee -a "${QLOG}"
grep " FAIL " "${QLOG}" | tee -a "${QLOG}" || echo "no failures" | tee -a "${QLOG}"
