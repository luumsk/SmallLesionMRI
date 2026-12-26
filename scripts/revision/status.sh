#!/usr/bin/env bash
# Progress of the revision runs: state and current epoch of every job in a job list.
#   bash scripts/revision/status.sh [scripts/revision/jobs_train.txt]
cd "$(dirname "$0")/../.."
source scripts/revision/env.sh
LIST=${1:-scripts/revision/jobs_train.txt}
printf "%-5s %-5s %-34s %-10s %s\n" data fold trainer state "epoch (last epoch time)"
grep -v '^\s*#' "${LIST}" | grep -v '^\s*$' | while read -r ID FOLD TRAINER; do
  case "${ID}" in 333) DS=Dataset333_MSLesSeg ;; 666) DS=Dataset666_LjubljanaMS ;; esac
  D="${nnUNet_results}/${DS}/${TRAINER}__nnUNetPlans__3d_fullres/fold_${FOLD}"
  ep=""; state="waiting"
  if ls "${D}"/training_log_*.txt >/dev/null 2>&1; then
    L=$(ls -t "${D}"/training_log_*.txt | head -n 1)
    ep=$(grep -o "Epoch [0-9][0-9]*" "${L}" | tail -n 1)
    t=$(grep -o "Epoch time: [0-9.]* s" "${L}" | tail -n 1)
    ep="${ep} (${t#Epoch time: })"
    state="training"
  fi
  [[ -f "${D}/checkpoint_final.pth" ]] && state="trained"
  [[ -f "${D}/validation/summary.json" || ( "${FOLD}" == all && -f "${D}/checkpoint_final.pth" ) ]] && state="validated"
  printf "%-5s %-5s %-34s %-10s %s\n" "${ID}" "${FOLD}" "${TRAINER}" "${state}" "${ep}"
done
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
