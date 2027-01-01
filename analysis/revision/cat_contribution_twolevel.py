"""CATMIL against its MIL-only variant and DiceCE on both test sets, with the paper's two-level bootstrap.

Same method as same_filter_twolevel.py (patients and fold models resampled jointly, 10,000
resamples), for the metrics used to assess what the CAT term adds to MIL.

  python analysis/revision/cat_contribution_twolevel.py [results/revision_2027-01]
Output: <dir>/cat_contribution_twolevel.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stats_significance import SEED, boot_weights, patient_of, weighted_mean  # noqa: E402

LESION = ["small_recall_mm3", "small_cov50_mm3", "fn_count", "lesion_f1", "fp_components"]
METRICS = [m + s for s in ("", "_pp5", "_pp20") for m in LESION] + ["dice", "hd95"]
LOWER_BETTER = ("fn_count", "fp_components", "hd95")


def main(folder):
    rows = []
    for tag, dataset in (("ms_test_orig", "MSLesSeg"), ("lj_test", "3D-MR-MS")):
        df = pd.read_csv(os.path.join(folder, f"{tag}_per_scan.csv"))
        cases = sorted(df.case.unique(), key=lambda c: (patient_of(c), c))
        patients = [patient_of(c) for c in cases]

        def table(model, metric):
            return (df[df.model == model].pivot(index="fold", columns="case", values=metric)
                    .reindex(index=range(5), columns=cases).to_numpy(float))

        for ref in ("MIL", "DiceCE"):
            for k in METRICS:
                a, b = table("CATMIL", k), table(ref, k)
                assert np.isfinite(a).all() and np.isfinite(b).all(), (tag, ref, k)
                w_scan, w_fold = boot_weights(patients, np.random.default_rng(SEED))
                boot = weighted_mean(a, w_scan, w_fold) - weighted_mean(b, w_scan, w_fold)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                d = pd.Series((a - b).mean(0)).groupby(patients).mean()
                better = (d < 0) if k.startswith(LOWER_BETTER) else (d > 0)
                rows.append(dict(dataset=dataset, reference=ref, metric=k, catmil=a.mean(), ref=b.mean(),
                                 delta=a.mean() - b.mean(), ci_low=lo, ci_high=hi,
                                 patients_favouring_catmil=int(better.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(folder, "cat_contribution_twolevel.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/revision_2027-01")
