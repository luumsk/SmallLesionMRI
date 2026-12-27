# Patient-grouped cross-validation and follow-up analyses: server runbook

Everything here runs on the GPU server. Training and prediction use the GPU; `evaluate.sh` is CPU only.
None of the original experiments are changed: the new runs use their own roots (set in `env.sh`):

| | original (read only) | new |
|---|---|---|
| preprocessed | `$SLS_DATA_ROOT/nnUNet_preprocessed` | `$SLS_DATA_ROOT/nnUNet_preprocessed_pg` (symlinks + new `splits_final.json`) |
| models | `$SLS_DATA_ROOT/nnUNet_results` | `$SLS_DATA_ROOT/nnUNet_results_pg` |
| test predictions | `$SLS_DATA_ROOT/SmallLesionMRI/...` | `$SLS_DATA_ROOT/SmallLesionMRI_pg/...` |
| logs | | `$SLS_DATA_ROOT/revision_logs` |

`SLS_DATA_ROOT` comes from `scripts/config.sh` (default `/media/storage/luu`).

## Files

| file | what it does |
|---|---|
| `splits/Dataset333_MSLesSeg_patient_grouped_splits_final.json` | the new MSLesSeg split: 47 patients in 5 folds, all timepoints of a patient in one fold, 16–17 scans per fold |
| `make_patient_splits.py` | builds that split and checks any split file for patients spread over folds |
| `setup_server.sh` | one-time setup: checks, new roots, unpacking |
| `jobs_train.txt` | the training jobs in priority order (P1 … P6) |
| `run_queue.sh`, `job.sh` | run the jobs N at a time; each job trains, checks it used the new split, then predicts the test set |
| `status.sh` | progress of every job |
| `evaluate.sh` | all analyses after training (CPU) |
| `slsseg/.../nnUNetTrainerCATMIL_weights.py` | CATMIL with other loss weights, one trainer name per setting |
| `analysis/revision/*.py` | the analyses called by `evaluate.sh` |

## 1. Get the code onto the server and activate the environment

```bash
cd <repo on the server> && git pull          # or copy the files above
source /media/storage/luu/slsseg_venv/bin/activate   # your training environment
pip install -r requirements.txt               # nothing new for training (comploss==0.1.1, slsseg -e)
```

For the location analysis only (step 6): `pip install antspyx nilearn matplotlib`.

## 2. Setup (once, about 5 minutes)

```bash
bash scripts/revision/setup_server.sh 2>&1 | tee setup.log
```

Check its output:
* section 2: MSLesSeg reports **21** patients with scans in more than one fold (the old split); 3D-MR-MS reports **0**, and its identifiers look like one scan per patient (`patient03`, …);
* section 3 prints **identical** (the server's case names match Table S3). If it prints DIFFERENT the script stops: do not continue; inspect `setup.log` first;
* section 4 ends with `patients with scans in more than one fold: 0`.

## 3. Start the training queue

Inside tmux, so it keeps running when you log out:

```bash
tmux new -s rev
N=2 bash scripts/revision/run_queue.sh scripts/revision/jobs_train.txt
# detach: Ctrl-b d      re-attach later: tmux attach -t rev
```

After about 30 minutes, in another shell:

```bash
bash scripts/revision/status.sh
```

It shows the epoch and the last epoch time of each job, and the GPU use. **One model takes about
150 × epoch time** (e.g. 120 s → 5 h). If the 40 GB GPU uses less than about 25 GB and its
utilisation is below about 90%, a third job fits: stop the queue (Ctrl-c in the tmux window) and
start it again with `N=3`; interrupted jobs continue from their last checkpoint.

The queue is resumable: after a crash, reboot or Ctrl-c, run the same command again. Finished
jobs are skipped. A failed job does not stop the queue; the summary at the end lists it.

There are 49 jobs, most important first. P1 and P2 redo the cross-validation table and compare MIL
with CATMIL, P3 repeats that comparison on 3D-MR-MS, P4 checks the loss weights; P5 and P6 are optional. If the time is short, cut whole groups from the bottom of `jobs_train.txt`; the queue
reads the file when it starts, so stop and restart it after a change.

## 4. Early results (optional, while the queue still runs)

When `status.sh` shows all P1 and P2 lines (dataset 333: CATMIL, nnUNetTrainer, CCDiceCE, Tversky,
FocalTversky, MIL, folds 0–4) as
`validated`:

```bash
WORKERS=4 bash scripts/revision/evaluate.sh oof ms new
tar czf revision_results_early.tgz results/revision_2027-01
```

and copy the `.tgz` back. This gives the leakage-free cross-validation and the MIL vs CATMIL comparison.

## 5. Atlas files for the location analysis (once)

Needs internet (nilearn downloads the MNI152 template, Harvard-Oxford and AAL):

```bash
python analysis/revision/lesion_location.py prepare-atlas --atlas-dir scripts/atlas
```

If the server has no internet, run the same command on another computer and copy `scripts/atlas/` over.

## 6. All analyses, after the queue has finished

```bash
export BRAINMASK_3DMRMS=<folder with patientXX/patientXX_brainmask.nii.gz of 3D-MR-MS>  # for the 3D-MR-MS locations
bash scripts/revision/evaluate.sh 2>&1 | tail -n 5
tar czf revision_results.tgz results/revision_2027-01
```

`evaluate.sh` runs: `oof`, `ms`, `lj`, `weights`, `new`, `location` (one step: `bash scripts/revision/evaluate.sh lj`).
Its log is `results/revision_2027-01/evaluate.log`; a failed step is marked `!!!!` and the others still run.
Copy `revision_results.tgz` back (CSV files and small QC images only).

## Troubleshooting

| symptom | what to do |
|---|---|
| `FAIL … see <log>` | read the end of that log in `$SLS_DATA_ROOT/revision_logs/`, fix, run the queue again |
| `CUDA out of memory` | run with a smaller `N` |
| `training log does not show the patient-grouped split file` | the job did not use `nnUNet_preprocessed_pg`; check that `setup_server.sh` finished; delete that fold folder in `nnUNet_results_pg` and rerun |
| a model must be retrained from scratch | delete its `fold_k` folder in `nnUNet_results_pg` (and its folder in `SmallLesionMRI_pg`), rerun the queue |
| `ERROR: unset the COMPLOSS_* variables` | `unset COMPLOSS_LAMBDA_CAT COMPLOSS_LAMBDA_MIL` (they would override the loss weights) |
