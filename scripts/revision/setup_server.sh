#!/usr/bin/env bash
# One-time setup on the GPU server for the revision runs (patient-grouped cross-validation).
#
#   bash scripts/revision/setup_server.sh
#
# Nothing of the original experiments is changed or overwritten:
#   * new preprocessed root  $PG_PREPROCESSED : symlinks to the original preprocessed data;
#                                               only splits_final.json of Dataset333 is new
#   * new results root       $PG_RESULTS      : all new models
#   * new predictions root   $PG_PRED_ROOT    : test-set predictions of the new models
# The roots are set in scripts/revision/env.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/revision/env.sh   # also sources scripts/config.sh

ORIG_PRE="${ORIG_nnUNet_preprocessed}"
MS=Dataset333_MSLesSeg
LJ=Dataset666_LjubljanaMS
REPO_SPLIT=splits/${MS}_patient_grouped_splits_final.json
PY="${PYTHON:-python}"

echo "== 1. Environment"
"${PY}" - <<'EOF'
import importlib
import comploss, nnunetv2
print("comploss", comploss.__version__ if hasattr(comploss, "__version__") else "?")
m = importlib.import_module("nnunetv2.training.nnUNetTrainer.nnUNetTrainerCATMIL_weights")
for t in ["nnUNetTrainerCATMIL", "nnUNetTrainerCAT", "nnUNetTrainerMIL"]:
    importlib.import_module(f"nnunetv2.training.nnUNetTrainer.{t}")
print("trainers found: CATMIL, CAT, MIL, CATMIL_CAT0xMIL0y")
EOF
env | grep -q '^COMPLOSS_' && { echo "ERROR: unset the COMPLOSS_* variables first (they override the loss weights)"; exit 1; }

echo "== 2. Original splits (expected: MSLesSeg leaks, 3D-MR-MS does not)"
for d in "${MS}" "${LJ}"; do
  echo "-- ${d}"
  "${PY}" scripts/revision/make_patient_splits.py check "${ORIG_PRE}/${d}/splits_final.json" | tail -n 30 || true
done
echo "-- first 3D-MR-MS identifiers (each should be one patient, one scan):"
"${PY}" -c "import json;s=json.load(open('${ORIG_PRE}/${LJ}/splits_final.json'));k=sorted(set(s[0]['train'])|set(s[0]['val']));print(len(k),'cases:',k[:8],'...')"

echo "== 3. Rebuild the grouped split from the server's own identifiers and compare with the repository"
TMP=$(mktemp)
"${PY}" scripts/revision/make_patient_splits.py build --from-split "${ORIG_PRE}/${MS}/splits_final.json" --out "${TMP}" > /dev/null
if ! "${PY}" scripts/revision/make_patient_splits.py same "${TMP}" "${REPO_SPLIT}"; then
  echo "ERROR: the identifiers on the server differ from Table S3; inspect ${TMP} before going on"; exit 1
fi
rm -f "${TMP}"

echo "== 4. New preprocessed root ${PG_PREPROCESSED}"
mkdir -p "${PG_PREPROCESSED}/${MS}" "${PG_RESULTS}" "${PG_PRED_ROOT}" "${PG_LOGS}"
for e in "${ORIG_PRE}/${MS}"/*; do
  n=$(basename "${e}")
  [[ "${n}" == splits_final.json ]] && continue
  [[ -e "${PG_PREPROCESSED}/${MS}/${n}" ]] || ln -s "${e}" "${PG_PREPROCESSED}/${MS}/${n}"
done
cp "${ORIG_PRE}/${MS}/splits_final.json" "${PG_PREPROCESSED}/${MS}/splits_final_original_scan_level.json"
cp "${REPO_SPLIT}" "${PG_PREPROCESSED}/${MS}/splits_final.json"
[[ -e "${PG_PREPROCESSED}/${LJ}" ]] || ln -s "${ORIG_PRE}/${LJ}" "${PG_PREPROCESSED}/${LJ}"
"${PY}" scripts/revision/make_patient_splits.py check "${PG_PREPROCESSED}/${MS}/splits_final.json"

echo "== 5. Unpack the preprocessed data once (so parallel jobs do not race on it)"
# python -c, not a heredoc: the spawned worker processes cannot re-import a main script read from stdin
"${PY}" -c '
import sys
from nnunetv2.training.dataloading.utils import unpack_dataset
for d in sys.argv[1:]:
    print("unpacking", d, flush=True); unpack_dataset(d, True, False, 8)
' "${PG_PREPROCESSED}/${MS}/nnUNetPlans_3d_fullres" "${PG_PREPROCESSED}/${LJ}/nnUNetPlans_3d_fullres"

echo "== 6. Free GPU memory now:"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true
echo
echo "Setup done. Next: bash scripts/revision/run_queue.sh scripts/revision/jobs_train.txt"
