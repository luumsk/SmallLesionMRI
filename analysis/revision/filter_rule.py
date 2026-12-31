"""Minimum component size from the training lesions.

Rule: the largest filter (in voxels) that is larger than at most LIMIT % of the reference lesions
of at least 3 mm in the training set. Lesions and diameters as in analysis/lesion_extent.py.
Only cases with a training image are used (labelsTr of 3D-MR-MS also holds the test labels).

  python analysis/revision/filter_rule.py results/revision_2027-01/filter_rule.csv
"""
import os
import sys
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lesion_extent import label, lesion_extent  # noqa: E402

RAW = os.path.join(os.environ["SLS_DATA_ROOT"], "nnUNet_raw")
DATASETS = {"MSLesSeg": "Dataset333_MSLesSeg", "3D-MR-MS": "Dataset666_LjubljanaMS"}
LIMITS = (1.0, 1.5, 2.0)
MAX_VOX = 400  # larger lesions are far above 3 mm, so their diameter is not computed


def nii(folder):
    return sorted(f for f in os.listdir(folder) if f.endswith(".nii.gz") and not f.startswith("._"))


def measure(job):
    dataset, path = job
    img = nib.load(path)
    spacing = np.array(img.header.get_zooms()[:3], float)
    lab, _ = label(np.asarray(img.dataobj) > 0.5)
    rows = []
    for i, box in enumerate(ndimage.find_objects(lab), 1):
        xyz = np.argwhere(lab[box] == i)
        diameter = lesion_extent(xyz, spacing)[0] if len(xyz) <= MAX_VOX else np.inf
        rows.append((dataset, path, len(xyz), diameter, spacing.prod()))
    return rows


def main(out_csv):
    jobs = []
    for dataset, folder in DATASETS.items():
        train = {f[:-12] for f in nii(f"{RAW}/{folder}/imagesTr")}  # strip _000X.nii.gz
        jobs += [(dataset, f"{RAW}/{folder}/labelsTr/{c}.nii.gz") for c in sorted(train)]
    with Pool(4) as pool:
        les = pd.DataFrame(sum(pool.map(measure, jobs, chunksize=1), []),
                           columns=["dataset", "case", "vox", "diameter", "voxel_mm3"])
    rows = []
    for dataset, g in les.groupby("dataset"):
        big = g[g.diameter >= 3].vox
        for limit in LIMITS:
            size = max(s for s in range(1, MAX_VOX) if (big < s).mean() * 100 <= limit)
            rows.append(dict(dataset=dataset, scans=g.case.nunique(), lesions_3mm=len(big), limit_pct=limit,
                             filter_vox=size, filter_mm3=size * g.voxel_mm3.median(),
                             removed_pct=(big < size).mean() * 100))
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
