# Paths of the revision runs. Sourced by every script in scripts/revision/.
# Override any of them in the environment, e.g. PG_RESULTS=/data/x bash scripts/revision/run_queue.sh ...
_rev_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${_rev_dir}/../config.sh"

# the original roots (read only)
export ORIG_nnUNet_preprocessed="${ORIG_nnUNet_preprocessed:-${nnUNet_preprocessed}}"
export ORIG_nnUNet_results="${ORIG_nnUNet_results:-${nnUNet_results}}"

# the new roots
export PG_PREPROCESSED="${PG_PREPROCESSED:-$SLS_DATA_ROOT/nnUNet_preprocessed_pg}"
export PG_RESULTS="${PG_RESULTS:-$SLS_DATA_ROOT/nnUNet_results_pg}"
export PG_PRED_ROOT="${PG_PRED_ROOT:-$SLS_DATA_ROOT/SmallLesionMRI_pg}"   # <dataset>/final_checkpoints/<model>/fold_k
export PG_LOGS="${PG_LOGS:-$SLS_DATA_ROOT/revision_logs}"

# nnU-Net reads these; from here on every nnUNetv2_* call uses the new roots
export nnUNet_preprocessed="${PG_PREPROCESSED}"
export nnUNet_results="${PG_RESULTS}"
# nnUNet_raw stays the original one (images and labels are not changed)
