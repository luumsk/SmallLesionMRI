#!/usr/bin/env bash
# Every revision analysis, after the training queue (CPU only; run on the server, where the data is).
#
#   bash scripts/revision/evaluate.sh            # all steps
#   bash scripts/revision/evaluate.sh oof ms     # only some steps
#
# Steps:
#   oof        Table S3 / cross-validation section on the patient-grouped folds (oof_evaluation.py)
#   ms         MSLesSeg test set and cross-validation: physical cutoff, false-positive components,
#              CATMIL vs the other losses, MIL and CAT (eval_predictions.py)
#   lj         3D-MR-MS test set and cross-validation (24 training patients, one scan each), incl. the
#              new MIL and CAT models
#   weights    loss-weight sweep: 3D-MR-MS (new) and MSLesSeg (original fold_all models)
#   new        new vs persistent lesions on MSLesSeg follow-up scans (new_lesions.py)
#   location   McDonald locations (lesion_location.py; needs antspyx, scripts/atlas and,
#              for 3D-MR-MS, BRAINMASK_3DMRMS)
# A step whose predictions are missing is skipped with a warning; a failed step does not stop
# the others. Everything goes to results/revision_2027-01/ (log: evaluate.log); copy that folder
# back, or: tar czf revision_results.tgz results/revision_2027-01
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/revision/env.sh

PY="${PYTHON:-python}"
W="${WORKERS:-8}"
OUT=results/revision_2027-01
mkdir -p "${OUT}"
LOG="${OUT}/evaluate.log"
RAW_MS="${nnUNet_raw}/Dataset333_MSLesSeg"
RAW_LJ="${nnUNet_raw}/Dataset666_LjubljanaMS"
NEW_MS="${PG_PRED_ROOT}/MSLesSeg/final_checkpoints"
NEW_LJ="${PG_PRED_ROOT}/LjubljanaMS/final_checkpoints"
OLD_MS="${PRED_ROOT}/final_checkpoints"
OLD_LJ="${LJ_PRED_ROOT:-$SLS_DATA_ROOT/SmallLesionMRI/LjubljanaMS}/final_checkpoints"
VAL="${PG_RESULTS}/Dataset333_MSLesSeg"
VAL_LJ_NEW="${PG_RESULTS}/Dataset666_LjubljanaMS"
VAL_LJ_OLD="${ORIG_nnUNet_results}/Dataset666_LjubljanaMS"
EV=(analysis/revision/eval_predictions.py --workers "${W}" --out "${OUT}")

step() {  # step <name> <command...>
  local name=$1; shift
  echo "==== ${name}  $(date '+%F %T')" | tee -a "${LOG}"
  "$@" 2>&1 | tee -a "${LOG}"
  local rc=${PIPESTATUS[0]}
  [[ ${rc} -ne 0 ]] && echo "!!!! ${name} FAILED (exit ${rc})" | tee -a "${LOG}"
  return 0
}

do_oof() {
  step "oof: patient-grouped cross-validation (81 scans / 47 patients) + test" \
    env OOF_RESULTS="${PG_RESULTS}" OOF_TEST_PRED="${NEW_MS}" OOF_OUT="${OUT}/oof_pg" \
    "${PY}" analysis/oof_evaluation.py "${W}"
}

do_ms() {
  step "ms_test_pg: MSLesSeg test set, new models" "${PY}" "${EV[@]}" --tag ms_test_pg --gt "${RAW_MS}/labelsTs" \
    --model CATMIL="${NEW_MS}/CATMIL/fold_{fold}" --model MIL="${NEW_MS}/MIL/fold_{fold}" \
    --model CAT="${NEW_MS}/CAT/fold_{fold}" --model DiceCE="${NEW_MS}/nnUNet/fold_{fold}" \
    --model Tversky="${NEW_MS}/Tversky/fold_{fold}" --model FocalTversky="${NEW_MS}/FocalTversky/fold_{fold}" \
    --model CCDiceCE="${NEW_MS}/CCDiceCE/fold_{fold}"
  step "ms_oof_pg: MSLesSeg patient-grouped cross-validation" "${PY}" "${EV[@]}" --tag ms_oof_pg --gt "${RAW_MS}/labelsTr" \
    --model CATMIL="${VAL}/nnUNetTrainerCATMIL__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model MIL="${VAL}/nnUNetTrainerMIL__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model CAT="${VAL}/nnUNetTrainerCAT__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model DiceCE="${VAL}/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model Tversky="${VAL}/nnUNetTrainerTversky__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model FocalTversky="${VAL}/nnUNetTrainerFocalTversky__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model CCDiceCE="${VAL}/nnUNetTrainerCCDiceCE__nnUNetPlans__3d_fullres/fold_{fold}/validation"
  step "ms_test_orig: MSLesSeg test set, models of the submitted paper" "${PY}" "${EV[@]}" --tag ms_test_orig \
    --gt "${RAW_MS}/labelsTs" \
    --model CATMIL="${OLD_MS}/CATMIL/fold_{fold}" --model DiceCE="${OLD_MS}/nnUNet/fold_{fold}" \
    --model Tversky="${OLD_MS}/Tversky/fold_{fold}" --model FocalTversky="${OLD_MS}/FocalTversky/fold_{fold}" \
    --model CCDiceCE="${OLD_MS}/CCDiceCE/fold_{fold}" --model MIL="${OLD_MS}/MIL/fold_{fold}" \
    --model CAT="${OLD_MS}/CAT/fold_{fold}"
}

do_lj() {
  step "lj_test: 3D-MR-MS test set (paper models + new MIL and CAT)" "${PY}" "${EV[@]}" --tag lj_test \
    --gt "${RAW_LJ}/labelsTs" \
    --model CATMIL="${OLD_LJ}/CATMIL/fold_{fold}" --model DiceCE="${OLD_LJ}/nnUNet/fold_{fold}" \
    --model Tversky="${OLD_LJ}/Tversky/fold_{fold}" --model FocalTversky="${OLD_LJ}/FocalTversky/fold_{fold}" \
    --model CCDiceCE="${OLD_LJ}/CCDiceCE/fold_{fold}" \
    --model MIL="${NEW_LJ}/MIL/fold_{fold}" --model CAT="${NEW_LJ}/CAT/fold_{fold}"
  step "lj_oof: 3D-MR-MS cross-validation (paper models + new MIL and CAT)" "${PY}" "${EV[@]}" --tag lj_oof \
    --gt "${RAW_LJ}/labelsTr" \
    --model CATMIL="${VAL_LJ_OLD}/nnUNetTrainerCATMIL__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model DiceCE="${VAL_LJ_OLD}/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model Tversky="${VAL_LJ_OLD}/nnUNetTrainerTversky__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model FocalTversky="${VAL_LJ_OLD}/nnUNetTrainerFocalTversky__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model CCDiceCE="${VAL_LJ_OLD}/nnUNetTrainerCCDiceCE__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model MIL="${VAL_LJ_NEW}/nnUNetTrainerMIL__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model CAT="${VAL_LJ_NEW}/nnUNetTrainerCAT__nnUNetPlans__3d_fullres/fold_{fold}/validation"
}

do_weights() {
  local m=() w
  for w in CAT01MIL02 CAT01MIL01 CAT02MIL01 CAT02MIL02; do m+=(--model "${w}=${NEW_LJ}/CATMIL_${w}/fold_{fold}"); done
  step "lj_weights: 3D-MR-MS loss weights (fold_all)" "${PY}" "${EV[@]}" --tag lj_weights --gt "${RAW_LJ}/labelsTs" \
    --folds all --ref CAT01MIL02 "${m[@]}"
  # the 0.1/0.2 setting is the main CATMIL configuration, so its fold_all model is stored under CATMIL/
  m=(--model "CAT01MIL02=${OLD_MS}/CATMIL/fold_{fold}")
  for w in CAT01MIL01 CAT02MIL01 CAT02MIL02; do m+=(--model "${w}=${OLD_MS}/${w}/CATMIL/fold_{fold}"); done
  step "ms_weights_orig: MSLesSeg loss weights (Appendix E models, fold_all)" "${PY}" "${EV[@]}" --tag ms_weights_orig \
    --gt "${RAW_MS}/labelsTs" --folds all --ref CAT01MIL02 "${m[@]}"
}

do_new() {
  local NL=(analysis/revision/new_lesions.py --workers "${W}" --out "${OUT}" --gt "${RAW_MS}/labelsTs" --gt "${RAW_MS}/labelsTr")
  step "new_ms_test_orig: new lesions, MSLesSeg test, paper models" "${PY}" "${NL[@]}" --tag ms_test_orig \
    --model CATMIL="${OLD_MS}/CATMIL/fold_{fold}" --model DiceCE="${OLD_MS}/nnUNet/fold_{fold}" \
    --model MIL="${OLD_MS}/MIL/fold_{fold}"
  step "new_ms_test_pg: new lesions, MSLesSeg test, new models" "${PY}" "${NL[@]}" --tag ms_test_pg \
    --model CATMIL="${NEW_MS}/CATMIL/fold_{fold}" --model DiceCE="${NEW_MS}/nnUNet/fold_{fold}" \
    --model MIL="${NEW_MS}/MIL/fold_{fold}"
  NL=(analysis/revision/new_lesions.py --workers "${W}" --out "${OUT}" --gt "${RAW_MS}/labelsTr" --gt "${RAW_MS}/labelsTs")
  step "new_ms_oof_pg: new lesions, MSLesSeg cross-validation, new models" "${PY}" "${NL[@]}" --tag ms_oof_pg \
    --model CATMIL="${VAL}/nnUNetTrainerCATMIL__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model DiceCE="${VAL}/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_{fold}/validation" \
    --model MIL="${VAL}/nnUNetTrainerMIL__nnUNetPlans__3d_fullres/fold_{fold}/validation"
}

do_location() {
  local ATLAS="${PV_ATLAS_DIR:-scripts/atlas}"
  local LL=(analysis/revision/lesion_location.py run --atlas-dir "${ATLAS}" --out "${OUT}" --cache "${OUT}/atlas_cache" --qc)
  step "location_ms: MSLesSeg test, paper models" "${PY}" "${LL[@]}" --tag ms_test_orig --dataset MSLesSeg \
    --model CATMIL="${OLD_MS}/CATMIL/fold_{fold}" --model DiceCE="${OLD_MS}/nnUNet/fold_{fold}" \
    --model MIL="${OLD_MS}/MIL/fold_{fold}"
  if [[ -n "${BRAINMASK_3DMRMS:-}" ]]; then
    step "location_lj: 3D-MR-MS test, paper models" "${PY}" "${LL[@]}" --tag lj_test --dataset 3D-MR-MS \
      --model CATMIL="${OLD_LJ}/CATMIL/fold_{fold}" --model DiceCE="${OLD_LJ}/nnUNet/fold_{fold}"
  else
    echo "location_lj skipped: set BRAINMASK_3DMRMS to the 3D-MR-MS brain-mask folder" | tee -a "${LOG}"
  fi
}

STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(oof ms lj weights new location)
for s in "${STEPS[@]}"; do
  case "${s}" in
    oof|ms|lj|weights|new|location) "do_${s}" ;;
    *) echo "unknown step ${s}" >&2; exit 1 ;;
  esac
done
echo "Done. Results in ${OUT} (failed steps: $(grep -c '^!!!!' "${LOG}"))"
