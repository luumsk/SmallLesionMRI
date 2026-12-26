"""Are the small lesions that CATMIL recovers new lesions?

MSLesSeg is longitudinal: the timepoints T1, T2, ... of a patient are co-registered (same grid;
checked for every pair). For every follow-up scan T_k (k >= 2), each reference lesion is labelled
  new         no voxel overlaps the reference lesions of the previous timepoint T_(k-1), after
              dilating those by D voxels (D = 1 main; 0 and 2 as sensitivity)
  persistent  otherwise.
Baseline scans (T1) have no prior and are left out. The label is an image-based proxy of a
"new T2 lesion" (it does not separate new from enlarging lesions).

Then, per model and fold, a lesion is detected if a predicted component overlaps it (as in the
paper; with --pp5 also after removing components < 5 voxels). Reported:
  * recall of small (<= 150 mm^3) new and small persistent lesions, per model (mean over folds)
  * the lesions detected by REF and missed by BASE in the same fold ("recovered"), split into
    new and persistent, per fold model and in total

Patient-grouped folds keep all timepoints of a patient in the same set, so the previous
timepoint is always found in one of the --gt folders.

  python analysis/revision/new_lesions.py --tag ms_test_pg \
      --gt $nnUNet_raw/Dataset333_MSLesSeg/labelsTs --gt $nnUNet_raw/Dataset333_MSLesSeg/labelsTr \
      --model CATMIL=$PG_PRED_ROOT/MSLesSeg/final_checkpoints/CATMIL/fold_{fold} \
      --model DiceCE=$PG_PRED_ROOT/MSLesSeg/final_checkpoints/nnUNet/fold_{fold} \
      --ref CATMIL --base DiceCE --out results/revision_2027-01
Outputs: <tag>_new_lesions.csv (one row per lesion, model, fold), <tag>_new_lesions_summary.csv.
"""
import argparse
import os
import re
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
STRUCT = ndimage.generate_binary_structure(3, 1)
SMALL_MM3 = 150.0
DILATIONS = [0, 1, 2]
MAIN_D = 1


def split_case(case):
    m = re.match(r"^(.+)_T(\d+)$", case)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def find_gt(gt_dirs, case):
    for d in gt_dirs:
        p = os.path.join(d, f"{case}.nii.gz")
        if os.path.isfile(p):
            return p
    return None


def load(p):
    img = nib.load(p)
    return img, np.asarray(img.dataobj).astype(np.float32) > 0.5


def lesion_table(case, gt_dirs):
    """Reference lesions of a follow-up scan with their new/persistent labels, or None."""
    patient, t = split_case(case)
    if patient is None or t < 2:
        return None
    prev = find_gt(gt_dirs, f"{patient}_T{t - 1}")
    if prev is None:
        print(f"WARNING: {case}: previous timepoint not found, skipped", flush=True)
        return None
    img, gt = load(find_gt(gt_dirs, case))
    pimg, pgt = load(prev)
    if gt.shape != pgt.shape or not np.allclose(img.affine, pimg.affine, atol=1e-3):
        print(f"WARNING: {case}: timepoints are not on the same grid, skipped", flush=True)
        return None
    lab, n = ndimage.label(gt, structure=STRUCT)
    vox = float(np.prod(img.header.get_zooms()[:3]))
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    rows = {"lesion_id": np.arange(1, n + 1), "size_vox": size, "size_mm3": size * vox}
    for d in DILATIONS:
        p = ndimage.binary_dilation(pgt, STRUCT, iterations=d) if d else pgt
        overlap = ndimage.maximum(p, lab, np.arange(1, n + 1)) if n else np.array([])
        rows[f"new_d{d}"] = ~np.asarray(overlap, bool)
    return lab, n, pd.DataFrame(rows)


def job(a):
    case, gt_dirs, preds = a  # preds: list of (model, fold, path)
    t = lesion_table(case, gt_dirs)
    if t is None:
        return pd.DataFrame()
    lab, n, les = t
    if n == 0:
        return pd.DataFrame()
    out = []
    ids = np.arange(1, n + 1)
    for model, fold, path in preds:
        pr = load(path)[1]
        plab, pn = ndimage.label(pr, structure=STRUCT)
        psize = np.bincount(plab.ravel(), minlength=pn + 1)
        # size of the largest predicted component overlapping each lesion
        big = np.where(lab > 0, psize[plab] * (plab > 0), 0)
        hit = ndimage.maximum(big, lab, ids)
        d = les.copy()
        d["detected"] = np.asarray(hit) >= 1
        d["detected_pp5"] = np.asarray(hit) >= 5
        d.insert(0, "fold", fold)
        d.insert(0, "model", model)
        d.insert(0, "case", case)
        out.append(d)
    return pd.concat(out)


def summarize(df, ref, base):
    rows = []
    small = df[df.size_mm3 <= SMALL_MM3].copy()
    for d in DILATIONS:
        col = f"new_d{d}"
        for det in ("detected", "detected_pp5"):
            for model, g in small.groupby("model"):
                per_fold = g.groupby(["fold", col])[det].mean().unstack(col)
                rows.append({"dilation": d, "detection": det, "quantity": f"small recall, {model}",
                             "new": per_fold.get(True, pd.Series(dtype=float)).mean(),
                             "persistent": per_fold.get(False, pd.Series(dtype=float)).mean()})
            # recovered: detected by ref, missed by base, same lesion and fold
            key = ["case", "fold", "lesion_id"]
            a = small[small.model == ref].set_index(key)
            b = small[small.model == base].set_index(key)
            common = a.index.intersection(b.index)
            if len(common):
                a, b = a.loc[common], b.loc[common]
                rec = a[a[det] & ~b[det]]
                rev = a[~a[det] & b[det]]
                nf = a.reset_index().fold.nunique()
                for name, sel in ((f"recovered by {ref} (missed by {base}), per fold model", rec),
                                  (f"recovered by {base} (missed by {ref}), per fold model", rev)):
                    rows.append({"dilation": d, "detection": det, "quantity": name,
                                 "new": float(sel[col].sum()) / nf, "persistent": float((~sel[col]).sum()) / nf})
            n_new = small[(small.model == ref) & small[col]].groupby("fold").size().mean()
            n_per = small[(small.model == ref) & ~small[col]].groupby("fold").size().mean()
            rows.append({"dilation": d, "detection": det, "quantity": "small reference lesions (count)",
                         "new": n_new, "persistent": n_per})
    s = pd.DataFrame(rows)
    counts = ~s.quantity.str.startswith("small recall")
    s = s.assign(share_new=np.where(counts, s.new / (s.new + s.persistent), np.nan))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gt", action="append", required=True, help="reference folder(s); first = scans evaluated")
    ap.add_argument("--model", action="append", required=True, help="NAME=path with {fold}")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ref", default="CATMIL")
    ap.add_argument("--base", default="DiceCE")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "revision_2027-01"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    preds = {}
    for spec in a.model:
        name, pattern = spec.split("=", 1)
        for k in a.folds.split(","):
            d = pattern.replace("{fold}", k)
            if not os.path.isdir(d):
                print(f"WARNING: missing {d}, skipped", flush=True)
                continue
            for f in os.listdir(d):
                if f.endswith(".nii.gz"):
                    preds.setdefault(f[:-7], []).append((name, k, os.path.join(d, f)))
    cases = sorted(c for c in preds if find_gt([a.gt[0]], c) and (split_case(c)[1] or 0) >= 2)
    print(f"[{a.tag}] {len(cases)} follow-up scans: {cases}")
    if not cases:
        return
    with Pool(a.workers) as p:
        df = pd.concat(p.map(job, [(c, a.gt, preds[c]) for c in cases], chunksize=1))
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, f"{a.tag}_new_lesions.csv"), index=False)
    s = summarize(df, a.ref, a.base)
    s.to_csv(os.path.join(a.out, f"{a.tag}_new_lesions_summary.csv"), index=False)
    print(s[(s.dilation == MAIN_D)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
