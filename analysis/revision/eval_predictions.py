"""Per-scan lesion metrics of saved predictions, with a paired patient-level bootstrap.

Besides the metrics of the paper (as in analysis/oof_evaluation.py:
6-connected components, a reference lesion is detected if a predicted component overlaps it,
lesion F1 from lesion-wise recall and component-wise precision) it adds:
  small_recall_mm3   recall of reference lesions <= 150 mm^3 (one physical cutoff for both
                     datasets; equal to small_recall on MSLesSeg, whose voxels are 1 mm^3)
  small_cov50_mm3    the same recall with a stricter criterion: at least 50% of the lesion voxels
                     are predicted (outlining of small lesions, not only detection)
  hd95               95th percentile of the symmetric surface distances in mm (evaluation/multiscale_eval.py,
                     as in the paper; an empty prediction has no HD95 and is left out of its mean)
  fp_components      predicted components that overlap no reference lesion (count per scan)
each without filtering and after removing predicted components smaller than 5 and 20 voxels
(suffixes _pp5, _pp20). For the unfiltered and _pp5 metrics, every scan is checked against
oof_evaluation.scan_metrics, so the numbers match the paper's definitions exactly.

Aggregation as in the paper: per scan, mean over the fold models that predicted it; then mean
over scans. The bootstrap resamples patients (all scans of a patient together) and reports
the paired difference REF - model with a 95% percentile interval and the share of patients in
which REF is better.

  python analysis/revision/eval_predictions.py --tag ms_test_pg \
      --gt $nnUNet_raw/Dataset333_MSLesSeg/labelsTs \
      --model CATMIL=$PG_PRED_ROOT/MSLesSeg/final_checkpoints/CATMIL/fold_{fold} \
      --model DiceCE=$PG_PRED_ROOT/MSLesSeg/final_checkpoints/nnUNet/fold_{fold} \
      --folds 0,1,2,3,4 --ref CATMIL --out results/revision_2027-01

{fold} in a model path is replaced by each fold; a folder that does not exist is skipped with
a warning. For cross-validation predictions use .../fold_{fold}/validation with --gt labelsTr
(each scan is then predicted by exactly one fold model).
Outputs: <out>/<tag>_per_scan.csv, <tag>_summary.csv, <tag>_bootstrap.csv.
"""
import argparse
import importlib.util
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("oof_evaluation", os.path.join(HERE, "..", "oof_evaluation.py"))
oof = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oof)

sys.path.insert(0, os.path.join(HERE, "..", "..", "evaluation"))
import multiscale_eval as me  # noqa: E402

STRUCT = ndimage.generate_binary_structure(3, 1)
SMALL_VOX, SMALL_MM3, MIN_COVER, EPS = 150, 150.0, 0.5, 1e-8
FILTERS = {"": 0, "_pp5": 5, "_pp20": 20}
BASE = ["small_recall", "small_recall_mm3", "small_cov50_mm3", "fn_count", "lesion_f1", "fp_components",
        "n_components"]
METRICS = ["dice", "hd95", "hd95_pp5", "n_lesions", "n_small", "n_small_mm3"] + [m + s for s in FILTERS for m in BASE]


def patient_of(case):
    m = re.match(r"^(.+)_T\d+$", case)
    return m.group(1) if m else case


def scan_metrics(gt, pr, voxel_mm3):
    g_lab, g_n = ndimage.label(gt, structure=STRUCT)
    p_lab, p_n = ndimage.label(pr, structure=STRUCT)
    g_size = np.bincount(g_lab.ravel(), minlength=g_n + 1)[1:]
    p_size = np.bincount(p_lab.ravel(), minlength=p_n + 1)
    pairs = np.unique(np.stack([g_lab[gt], p_lab[gt]], 1), axis=0)
    pairs = pairs[pairs[:, 1] > 0]
    hit = np.zeros(g_n + 1, dtype=int)  # size of the largest predicted component overlapping each lesion
    np.maximum.at(hit, pairs[:, 0], p_size[pairs[:, 1]])
    hit = hit[1:]
    matched = np.zeros(p_n + 1, dtype=bool)
    matched[pairs[:, 1]] = True
    matched, p_size = matched[1:], p_size[1:]
    small = g_size <= SMALL_VOX
    small_mm3 = g_size * voxel_mm3 <= SMALL_MM3
    out = {"dice": float(2 * (gt & pr).sum() / (gt.sum() + pr.sum() + EPS)), "n_lesions": int(g_n),
           "n_small": int(small.sum()), "n_small_mm3": int(small_mm3.sum())}
    for sfx, k in FILTERS.items():
        det = hit >= max(k, 1)
        keep = p_size >= max(k, 1)
        # voxels of each reference lesion covered by the predicted components that are kept
        kept_vox = np.concatenate([[False], keep])[p_lab]
        covered = np.bincount(g_lab[gt & kept_vox], minlength=g_n + 1)[1:]
        cov50 = covered >= MIN_COVER * g_size
        rec = det.sum() / (g_n + EPS)
        prec = matched[keep].sum() / (keep.sum() + EPS)
        out[f"small_recall{sfx}"] = float((det & small).sum() / (small.sum() + EPS))
        out[f"small_recall_mm3{sfx}"] = float((det & small_mm3).sum() / (small_mm3.sum() + EPS))
        out[f"small_cov50_mm3{sfx}"] = float((cov50 & small_mm3).sum() / (small_mm3.sum() + EPS))
        out[f"fn_count{sfx}"] = int(g_n - det.sum())
        out[f"lesion_f1{sfx}"] = float(2 * prec * rec / (prec + rec + EPS))
        out[f"fp_components{sfx}"] = int((keep & ~matched).sum())
        out[f"n_components{sfx}"] = int(keep.sum())
    return out


def job(a):
    model, fold, case, path, gt_path = a
    g_img = nib.load(gt_path)
    gt = np.asarray(g_img.dataobj).astype(np.float32) > 0.5
    pr = np.asarray(nib.load(path).dataobj).astype(np.float32) > 0.5
    assert gt.shape == pr.shape, (path, gt.shape, pr.shape)
    voxel_mm3 = float(np.prod(g_img.header.get_zooms()[:3]))
    m = scan_metrics(gt, pr, voxel_mm3)
    ref = oof.scan_metrics(gt, pr)  # the paper's definitions
    for a_, b_ in [("small_recall", "small_recall"), ("fn_count", "fn_count"), ("lesion_f1", "lesion_f1"),
                   ("small_recall_pp5", "small_recall_pp5"), ("fn_count_pp5", "fn_count_pp5"),
                   ("lesion_f1_pp5", "lesion_f1_pp5"), ("dice", "dice")]:
        assert abs(m[a_] - ref[b_]) < 1e-9, (path, a_, m[a_], ref[b_])
    gt_me, spacing = me.load_nii_mask(Path(gt_path))
    p_lab, p_n = ndimage.label(pr, structure=STRUCT)
    keep = np.bincount(p_lab.ravel(), minlength=p_n + 1) >= 5
    keep[0] = False
    for name, mask in (("hd95", pr), ("hd95_pp5", keep[p_lab])):
        v = me.hd95_mm(gt_me, mask.astype(gt_me.dtype), spacing)
        m[name] = v if np.isfinite(v) else np.nan
    return {"model": model, "fold": fold, "case": case, "patient": patient_of(case),
            "voxel_mm3": voxel_mm3, **m}


def jobs(models, folds, gt_dir):
    for name, pattern in models:
        for k in folds:
            d = pattern.replace("{fold}", str(k))
            if not os.path.isdir(d):
                print(f"WARNING: missing {d}, skipped", flush=True)
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith(".nii.gz") and os.path.isfile(os.path.join(gt_dir, f)):
                    yield name, k, f[:-7], os.path.join(d, f), os.path.join(gt_dir, f)


def bootstrap(per_case, ref, n, seed=0):
    """per_case: one row per (model, case). Paired patient bootstrap of ref - model."""
    rng = np.random.default_rng(seed)
    models = [m for m in per_case.model.unique() if m != ref]
    cols = [c for c in METRICS if c not in ("n_lesions", "n_small", "n_small_mm3")]
    # per patient: mean over its scans, for the cases both models have
    rows = []
    for m in models:
        pair = per_case[per_case.model.isin([ref, m])]
        common = set(pair[pair.model == ref].case) & set(pair[pair.model == m].case)
        pair = pair[pair.case.isin(common)]
        if pair.empty:
            continue
        # scan-level sums per patient, so a resample weights scans as the point estimate does
        a = pair[pair.model == ref].set_index("case").sort_index()
        b = pair[pair.model == m].set_index("case").sort_index()
        diff = a[cols] - b[cols]
        diff["patient"] = a["patient"]
        pat = diff.groupby("patient")[cols].agg(["sum", "count"])
        pats = pat.index.values
        sums = np.stack([pat[(c, "sum")].values for c in cols], 1)
        cnt = np.stack([pat[(c, "count")].values for c in cols], 1)  # per metric: HD95 can be missing
        idx = rng.integers(0, len(pats), size=(n, len(pats)))
        boot = sums[idx].sum(1) / cnt[idx].sum(1)
        point = diff[cols].mean()
        per_pat = diff.groupby("patient")[cols].mean()
        for j, c in enumerate(cols):
            rows.append({"comparison": f"{ref} - {m}", "metric": c, "diff": point[c],
                         "ci_lo": np.quantile(boot[:, j], 0.025), "ci_hi": np.quantile(boot[:, j], 0.975),
                         "n_patients": len(pats), "n_scans": int(cnt[:, j].sum()),
                         "share_patients_ref_higher": float((per_pat[c] > 0).mean()),
                         "share_patients_ref_lower": float((per_pat[c] < 0).mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gt", required=True, help="folder with the reference masks")
    ap.add_argument("--model", action="append", required=True, help="NAME=path with {fold}")
    ap.add_argument("--folds", default="0,1,2,3,4", help="e.g. 0,1,2,3,4 or all")
    ap.add_argument("--ref", default="CATMIL")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "revision_2027-01"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    models = [tuple(s.split("=", 1)) for s in a.model]
    folds = a.folds.split(",")
    os.makedirs(a.out, exist_ok=True)
    todo = list(jobs(models, folds, a.gt))
    if not todo:
        print(f"[{a.tag}] nothing to evaluate")
        return
    with Pool(a.workers) as p:
        df = pd.DataFrame(p.map(job, todo, chunksize=1))
    df.to_csv(os.path.join(a.out, f"{a.tag}_per_scan.csv"), index=False)

    cnt = df.groupby("model").agg(n_scans=("case", "nunique"), n_patients=("patient", "nunique"),
                                  n_fold_models=("fold", "nunique"))
    per_case = df.groupby(["model", "case", "patient"])[METRICS].mean().reset_index()
    summ = cnt.join(per_case.groupby("model")[METRICS].mean())
    summ["scans_without_small_mm3"] = (per_case.n_small_mm3 == 0).groupby(per_case.model).sum()
    order = [m for m, _ in models if m in summ.index]
    summ = summ.loc[order]
    summ.to_csv(os.path.join(a.out, f"{a.tag}_summary.csv"))
    show = ["n_scans", "n_patients", "n_fold_models", "dice", "hd95", "small_recall", "small_recall_mm3",
            "small_cov50_mm3", "fn_count", "lesion_f1", "fp_components", "lesion_f1_pp5", "fp_components_pp5", "lesion_f1_pp20",
            "fp_components_pp20"]
    print(f"\n[{a.tag}] mean over scans (each scan: mean over its fold models)")
    print(summ[show].round(4).to_string())
    if a.ref in summ.index and len(summ) > 1:
        bt = bootstrap(per_case, a.ref, a.n_boot)
        bt.to_csv(os.path.join(a.out, f"{a.tag}_bootstrap.csv"), index=False)
        key = ["small_recall", "small_recall_mm3", "small_cov50_mm3", "fn_count", "lesion_f1",
               "fp_components", "lesion_f1_pp5", "fp_components_pp5", "dice", "hd95"]
        print(f"\n[{a.tag}] paired patient bootstrap, {a.n_boot} resamples")
        print(bt[bt.metric.isin(key)].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
