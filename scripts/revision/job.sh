#!/usr/bin/env bash
# One revision job: train one nnU-Net model (one fold) in the new roots, then predict its test set.
#
#   bash scripts/revision/job.sh <dataset_id> <fold> <trainer>
#   e.g. bash scripts/revision/job.sh 333 0 nnUNetTrainerCATMIL
#
# Safe to re-run: a finished model is not retrained (training continues with --c from
# checkpoint_latest.pth if it was interrupted; validation is redone with --val if it is missing),
# and a complete prediction folder is not predicted again.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/revision/env.sh

ID=$1; FOLD=$2; TRAINER=$3
CONF=3d_fullres
case "${ID}" in
  333) DS=Dataset333_MSLesSeg;    PRED_DS=MSLesSeg ;;
  666) DS=Dataset666_LjubljanaMS; PRED_DS=LjubljanaMS ;;
  *) echo "unknown dataset ${ID}" >&2; exit 2 ;;
esac
# prediction folder name, as in the original final_checkpoints/: nnUNetTrainer -> nnUNet, nnUNetTrainerX -> X
MODEL="${TRAINER#nnUNetTrainer}"; MODEL="${MODEL#_}"; [[ -z "${MODEL}" ]] && MODEL=nnUNet

unset $(env | grep -o '^COMPLOSS_[A-Z_]*' || true)  # never let environment variables change the loss weights
FOLD_DIR="${nnUNet_results}/${DS}/${TRAINER}__nnUNetPlans__${CONF}/fold_${FOLD}"
LOG="${PG_LOGS}/${ID}_${TRAINER}_fold${FOLD}.log"
mkdir -p "${PG_LOGS}"
echo "$(date '+%F %T') START ${ID} ${TRAINER} fold ${FOLD} (GPU ${CUDA_VISIBLE_DEVICES:-0}) -> ${LOG}"

set +e
(
  set -e
  echo "nnUNet_preprocessed=${nnUNet_preprocessed}"
  echo "nnUNet_results=${nnUNet_results}"
  if [[ -f "${FOLD_DIR}/checkpoint_final.pth" ]]; then
    if [[ "${FOLD}" != all && ! -f "${FOLD_DIR}/validation/summary.json" ]]; then
      echo "checkpoint_final exists, validation missing: running --val"
      nnUNetv2_train "${ID}" "${CONF}" "${FOLD}" -tr "${TRAINER}" -device cuda --val
    else
      echo "already trained: ${FOLD_DIR}"
    fi
  elif [[ -f "${FOLD_DIR}/checkpoint_latest.pth" ]]; then
    echo "continuing from checkpoint_latest"
    nnUNetv2_train "${ID}" "${CONF}" "${FOLD}" -tr "${TRAINER}" -device cuda --c
  else
    nnUNetv2_train "${ID}" "${CONF}" "${FOLD}" -tr "${TRAINER}" -device cuda
  fi

  # safety check: the model must have used the patient-grouped split (MSLesSeg) and its own weights
  if [[ "${ID}" == 333 && "${FOLD}" != all ]]; then
    grep -q "Using splits from existing split file: ${PG_PREPROCESSED}/${DS}/splits_final.json" "${FOLD_DIR}"/training_log_*.txt \
      || { echo "ERROR: training log does not show the patient-grouped split file"; exit 3; }
  fi
  grep -h "CATMIL loss:" "${FOLD_DIR}"/training_log_*.txt | tail -n 1 || true

  # test-set prediction
  IN="${nnUNet_raw}/${DS}/imagesTs"
  OUT="${PG_PRED_ROOT}/${PRED_DS}/final_checkpoints/${MODEL}/fold_${FOLD}"
  # count cases, not channel 0 files: the channels of these datasets are numbered 0001-0003
  n_in=$(ls "${IN}"/*.nii.gz | sed -E 's/_[0-9]{4}\.nii\.gz$//' | sort -u | wc -l)
  n_out=$(ls "${OUT}"/*.nii.gz 2>/dev/null | wc -l || true)
  if [[ "${n_out}" -ge "${n_in}" ]]; then
    echo "test predictions complete: ${OUT}"
  else
    mkdir -p "${OUT}"
    PROB=(); [[ "${SAVE_PROB:-0}" == 1 ]] && PROB=(--save_probabilities)
    nnUNetv2_predict -i "${IN}" -o "${OUT}" -d "${ID}" -c "${CONF}" -f "${FOLD}" -tr "${TRAINER}" \
      -device cuda -chk checkpoint_final.pth ${PROB[@]+"${PROB[@]}"}
  fi

) >> "${LOG}" 2>&1
rc=$?
set -e
if [[ ${rc} -eq 0 ]]; then
  echo "$(date '+%F %T') DONE  ${ID} ${TRAINER} fold ${FOLD}"
else
  echo "$(date '+%F %T') FAIL  ${ID} ${TRAINER} fold ${FOLD} (exit ${rc}, see ${LOG})"
  exit 1
fi
