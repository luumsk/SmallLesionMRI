"""Small-lesion recall under stricter detection criteria (appendix table).

A lesion counts as detected if the default segmentation covers any of its voxels, or at
least 10, 25 or 50% of them. Recall is pooled over the reference lesions and averaged over
the five fold models; 95% CIs come from the two-level bootstrap of stats_significance.py.
A small lesion has at most 150 mm^3; --voxels uses the earlier limit of 150 voxels.

Usage: python analysis/revision/strict_detection.py [--voxels]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from stats_significance import SEED, boot_weights, patient_of  # noqa: E402

LESIONS = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "results", "lesion_tables", "lesions.csv")
MODELS = ["CATMIL", "DiceCE", "Tversky", "FocalTversky", "CCDiceCE"]
CRITERIA = [("any", None), (">=10%", 0.10), (">=25%", 0.25), (">=50%", 0.50)]


def main(size_col):
    les = pd.read_csv(LESIONS)
    rows = []
    for dataset in ["MSLesSeg", "3D-MR-MS"]:
        d = les[les.dataset == dataset]
        cases = sorted(d.case.unique(), key=lambda c: (patient_of(c), c))
        d = d[d[size_col] <= 150]
        for name, cov in CRITERIA:
            hit = d.assign(hit=d.detected if cov is None else d.coverage >= cov)

            def table(model, f):
                t = hit[hit.model == model].groupby(["fold", "case"]).hit.agg(f).unstack()
                return t.reindex(index=range(5), columns=cases).fillna(0).to_numpy(float)

            n, k = table("CATMIL", "size"), {m: table(m, "sum") for m in MODELS}
            row = dict(dataset=dataset, criterion=name, n=int(n[0].sum()),
                       **{m: k[m].sum() / n.sum() for m in MODELS})
            for ref in MODELS[1:]:
                ws, wf = boot_weights([patient_of(c) for c in cases], np.random.default_rng(SEED))
                pooled = lambda a: np.einsum("bf,fc,bc->b", wf, a, ws)
                boot = (pooled(k["CATMIL"]) - pooled(k[ref])) / pooled(n)
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                row.update({f"d_{ref}": row["CATMIL"] - row[ref], f"lo_{ref}": lo, f"hi_{ref}": hi})
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    vox = "--voxels" in sys.argv
    out = main("size_vox" if vox else "size_mm3")
    if not vox:
        out.to_csv(os.path.join(os.path.dirname(LESIONS), os.pardir, "revision_2027-01", "strict_detection_mm3.csv"),
                   index=False)
    for r in out.itertuples():
        print(f"{r.dataset:9s} {r.criterion:6s} n={r.n} " + " ".join(f"{getattr(r, m):.3f}" for m in MODELS)
              + "".join(f" | {m} {getattr(r, 'd_'+m):+.3f} [{getattr(r, 'lo_'+m):+.4f}, {getattr(r, 'hi_'+m):+.4f}]" for m in MODELS[1:]))
