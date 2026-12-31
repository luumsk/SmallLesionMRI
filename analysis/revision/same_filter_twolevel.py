"""CATMIL against each loss with the same size filter, with the paper's two-level bootstrap.

Reads the per-scan tables of eval_predictions.py (submitted models, MSLesSeg and 3D-MR-MS test
sets) and compares the losses without filter and after removing predicted components smaller
than 5 and 20 voxels. The bootstrap is that of analysis/stats_significance.py (patients and fold
models resampled jointly, 10,000 resamples). extra_fp_per_lesion is the difference in
false-positive components divided by the difference in detected lesions, both per scan.

  python analysis/revision/same_filter_twolevel.py [results/revision_2027-01]
Output: <dir>/same_filter_twolevel.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stats_significance import SEED, boot_weights, patient_of, weighted_mean  # noqa: E402

REFS = ["DiceCE", "Tversky", "FocalTversky", "CCDiceCE"]
METRICS = {"small_recall_mm3": True, "lesion_f1": True, "fn_count": False, "fp_components": False}


def main(folder):
    rows = []
    for tag, dataset in (("ms_test_orig", "MSLesSeg"), ("lj_test", "3D-MR-MS")):
        df = pd.read_csv(os.path.join(folder, f"{tag}_per_scan.csv"))
        cases = sorted(df.case.unique(), key=lambda c: (patient_of(c), c))
        patients = [patient_of(c) for c in cases]
        for sfx, size in (("", 0), ("_pp5", 5), ("_pp20", 20)):
            x = {(m, k): df[df.model == m].pivot(index="fold", columns="case", values=k + sfx)
                 .reindex(index=range(5), columns=cases).to_numpy(float)
                 for m in ["CATMIL"] + REFS for k in METRICS}
            for ref in REFS:
                fp = x["CATMIL", "fp_components"].mean() - x[ref, "fp_components"].mean()
                found = x[ref, "fn_count"].mean() - x["CATMIL", "fn_count"].mean()
                for k, higher in METRICS.items():
                    a, b = x["CATMIL", k], x[ref, k]
                    assert np.isfinite(a).all() and np.isfinite(b).all(), (tag, ref, k)
                    w_scan, w_fold = boot_weights(patients, np.random.default_rng(SEED))
                    boot = weighted_mean(a, w_scan, w_fold) - weighted_mean(b, w_scan, w_fold)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    d = pd.Series((a - b).mean(0)).groupby(patients).mean()
                    rows.append(dict(dataset=dataset, min_size=size, reference=ref, metric=k, catmil=a.mean(),
                                     ref=b.mean(), delta=a.mean() - b.mean(), ci_low=lo, ci_high=hi,
                                     patients_favouring_catmil=int(((d > 0) if higher else (d < 0)).sum()),
                                     extra_fp_per_lesion=fp / found))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(folder, "same_filter_twolevel.csv"), index=False)
    print(out[out.metric.isin(["small_recall_mm3", "lesion_f1", "fp_components"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/revision_2027-01")
