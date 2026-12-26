"""McDonald lesion locations of the reference lesions, and which of them each loss detects.

For every test scan, MNI-space atlas
maps are warped to the subject (ANTs affine + SyN of the MNI152 template to the brain-masked T2,
as in analysis/periventricular_flip.py), and each reference lesion gets a location label:
  infratentorial   >= 50% of its voxels in the warped brainstem (Harvard-Oxford) or
                   cerebellum (AAL) mask
  periventricular  within PV_MM (3) mm of the lateral ventricles (subject CSF inside the warped
                   Harvard-Oxford lateral-ventricle prior, as in periventricular_flip.py)
  juxtacortical    within JC_MM (1) mm of the warped Harvard-Oxford cerebral cortex
  other            none of these (deep / subcortical white matter)
in this order of priority. The labels are automated, atlas-based proxies of the radiological
definitions; they are not radiologist-reviewed. The raw distances and fractions are saved, so
other cutoffs can be applied to the CSV afterwards.

Step 1, once, needs nilearn and internet (run it anywhere and copy the folder if the server is
offline):
  python analysis/revision/lesion_location.py prepare-atlas --atlas-dir scripts/atlas
Step 2 (needs antspyx):
  python analysis/revision/lesion_location.py run --tag ms_test --dataset MSLesSeg \
      --model CATMIL=$PRED/CATMIL/fold_{fold} --model DiceCE=$PRED/nnUNet/fold_{fold} \
      --atlas-dir scripts/atlas --ref CATMIL --base DiceCE [--qc]
For 3D-MR-MS the released brain masks are needed: BRAINMASK_3DMRMS=<folder with
<case>/<case>_brainmask.nii.gz> (the nnU-Net copies of its images are not skull-stripped).
Outputs: <tag>_location_lesions.csv, <tag>_location_summary.csv, qc/ (with --qc).
"""
import argparse
import importlib.util
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("SLS_DATA_ROOT", "/Volumes/BACH2TB/Tunka")
RAW = {"MSLesSeg": "nnUNet_raw/Dataset333_MSLesSeg", "3D-MR-MS": "nnUNet_raw/Dataset666_LjubljanaMS"}
STRUCT = ndimage.generate_binary_structure(3, 1)
PV_MM, JC_MM, INFRA_FRAC, SMALL_MM3 = 3.0, 1.0, 0.5, 150.0
MAPS = ["lv_prob", "cortex_prob", "brainstem_prob", "cerebellum"]
LOCATIONS = ["infratentorial", "periventricular", "juxtacortical", "other"]


def _pv_module():
    spec = importlib.util.spec_from_file_location("periventricular_flip", os.path.join(HERE, "..", "periventricular_flip.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- step 1: atlas files
def prepare_atlas(atlas_dir):
    from nilearn import datasets
    os.makedirs(atlas_dir, exist_ok=True)
    tpl = datasets.load_mni152_template(resolution=1)
    nib.save(tpl, os.path.join(atlas_dir, "mni152_t1_1mm.nii.gz"))
    ho = datasets.fetch_atlas_harvard_oxford("sub-prob-1mm")
    img = ho.maps if hasattr(ho.maps, "affine") else nib.load(ho.maps)
    nib.save(img, os.path.join(atlas_dir, "ho_sub_prob_1mm.nii.gz"))  # also used by periventricular_flip.py
    probs = np.asarray(img.dataobj).astype(np.float32)
    scale = 100.0 if probs.max() > 1.5 else 1.0
    labels = list(ho.labels)
    names = labels[1:] if labels[0].lower() == "background" else labels  # map k <-> label k+1
    idx = {n: i for i, n in enumerate(names)}
    print("Harvard-Oxford maps used:", {n: idx[n] for n in ["Left Lateral Ventricle", "Right Lateral Ventricle",
          "Left Cerebral Cortex", "Right Cerebral Cortex", "Brain-Stem"]})
    out = {"lv_prob": probs[..., idx["Left Lateral Ventricle"]] + probs[..., idx["Right Lateral Ventricle"]],
           "cortex_prob": probs[..., idx["Left Cerebral Cortex"]] + probs[..., idx["Right Cerebral Cortex"]],
           "brainstem_prob": probs[..., idx["Brain-Stem"]]}
    for k, v in out.items():
        nib.save(nib.Nifti1Image((v / scale).astype(np.float32), img.affine), os.path.join(atlas_dir, f"{k}.nii.gz"))
    aal = datasets.fetch_atlas_aal(version="SPM12")
    a_img = nib.load(aal.maps)
    a = np.asarray(a_img.dataobj)
    ids = [int(i) for i, n in zip(aal.indices, aal.labels) if n.startswith("Cerebelum") or n.startswith("Vermis")]
    print(f"AAL cerebellum and vermis labels: {len(ids)}")
    nib.save(nib.Nifti1Image(np.isin(a, ids).astype(np.float32), a_img.affine),
             os.path.join(atlas_dir, "cerebellum.nii.gz"))
    print("atlas files written to", atlas_dir)


# ---------------------------------------------------------------- step 2: regions per scan
def warped_maps(t2, brain, ref_path, atlas_dir):
    """Register MNI152 to the subject T2 once and warp all atlas maps to the subject grid."""
    import ants
    ref = ants.image_read(ref_path)
    fixed = ants.from_numpy((t2 * brain).astype(np.float32), origin=ref.origin,
                            spacing=ref.spacing, direction=ref.direction)
    fixed_1mm = ants.resample_image(fixed, (1, 1, 1), use_voxels=False, interp_type=0)
    moving = ants.image_read(os.path.join(atlas_dir, "mni152_t1_1mm.nii.gz"))
    reg = ants.registration(fixed=fixed_1mm, moving=moving, type_of_transform="SyN",
                            aff_metric="mattes", syn_metric="mattes", random_seed=0)
    out = {}
    for k in MAPS:
        w = ants.apply_transforms(fixed=fixed, moving=ants.image_read(os.path.join(atlas_dir, f"{k}.nii.gz")),
                                  transformlist=reg["fwdtransforms"], interpolator="linear")
        out[k] = w.numpy().astype(np.float32)
    return out


def regions(dataset, case, cache_dir, atlas_dir):
    pv = _pv_module()
    raw = f"{ROOT}/{RAW[dataset]}"
    t2, zooms = pv.load(f"{raw}/imagesTs/{case}_0002.nii.gz")
    flair, _ = pv.load(f"{raw}/imagesTs/{case}_0003.nii.gz")
    if dataset == "3D-MR-MS":
        bm = os.environ.get("BRAINMASK_3DMRMS")
        if not bm:
            raise RuntimeError("set BRAINMASK_3DMRMS for 3D-MR-MS (see the docstring)")
        brain = ndimage.binary_fill_holes(pv.load(f"{bm}/{case}/{case}_brainmask.nii.gz")[0] > 0)
    else:
        brain = ndimage.binary_fill_holes(flair > 0)
    cache = os.path.join(cache_dir, f"{dataset}_{case}_atlas.npz")
    if os.path.exists(cache):
        maps = dict(np.load(cache))
    else:
        maps = warped_maps(t2, brain, f"{raw}/imagesTs/{case}_0003.nii.gz", atlas_dir)
        np.savez_compressed(cache, **maps)
    # lateral ventricles exactly as periventricular_flip.segment_lateral_ventricles, with this warp
    near = ndimage.distance_transform_edt(~(maps["lv_prob"] > 0.25), sampling=zooms) <= 3
    vent = pv.csf_mask(flair, t2, brain) & near
    lab, n = ndimage.label(vent, structure=STRUCT)
    if n:
        vol = ndimage.sum_labels(vent, lab, np.arange(1, n + 1)) * np.prod(zooms)
        vent = np.isin(lab, np.flatnonzero(vol >= 50) + 1)
    cortex = (maps["cortex_prob"] > 0.5) & brain
    infra = ((maps["brainstem_prob"] > 0.5) | (maps["cerebellum"] > 0.5)) & brain
    return {"t2": t2, "flair": flair, "zooms": zooms, "vent": vent, "cortex": cortex, "infra": infra}


def classify(les):
    loc = np.full(len(les), "other", dtype=object)
    loc[(les.dist_cortex_mm <= JC_MM).values] = "juxtacortical"
    loc[(les.dist_ventricle_mm <= PV_MM).values] = "periventricular"
    loc[(les.frac_infratentorial >= INFRA_FRAC).values] = "infratentorial"
    return loc


def process(dataset, case, preds, reg, gt_path, qc_dir=None):
    img = nib.load(gt_path)
    gt = np.asarray(img.dataobj).astype(np.float32) > 0.5
    zooms = reg["zooms"]
    lab, n = ndimage.label(gt, structure=STRUCT)
    if n == 0:
        return pd.DataFrame()
    ids = np.arange(1, n + 1)
    vdist = ndimage.distance_transform_edt(~reg["vent"], sampling=zooms) if reg["vent"].any() else np.full(gt.shape, np.inf)
    cdist = ndimage.distance_transform_edt(~reg["cortex"], sampling=zooms) if reg["cortex"].any() else np.full(gt.shape, np.inf)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    les = pd.DataFrame({
        "dataset": dataset, "case": case, "lesion_id": ids, "size_vox": size,
        "size_mm3": size * float(np.prod(zooms)),
        "dist_ventricle_mm": ndimage.minimum(vdist, lab, ids),
        "dist_cortex_mm": ndimage.minimum(cdist, lab, ids),
        "frac_infratentorial": ndimage.mean(reg["infra"].astype(float), lab, ids)})
    les = les.assign(location=classify(les))
    if qc_dir:
        qc_image(os.path.join(qc_dir, f"{dataset}_{case}.png"), reg, gt, f"{dataset} {case}")
    out = []
    for model, fold, path in preds:
        pr = np.asarray(nib.load(path).dataobj).astype(np.float32) > 0.5
        plab, pn = ndimage.label(pr, structure=STRUCT)
        psize = np.bincount(plab.ravel(), minlength=pn + 1)
        big = np.where(lab > 0, psize[plab] * (plab > 0), 0)
        hit = np.asarray(ndimage.maximum(big, lab, ids))
        d = les.copy()
        d.insert(2, "fold", fold)
        d.insert(2, "model", model)
        d["detected"], d["detected_pp5"] = hit >= 1, hit >= 5
        out.append(d)
    return pd.concat(out)


def qc_image(path, reg, gt, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = np.linspace(0.15, 0.85, 6) * gt.shape[2]
    fig, ax = plt.subplots(1, 6, figsize=(18, 3.6))
    for j, z in enumerate(zs.astype(int)):
        ax[j].imshow(np.rot90(reg["flair"][:, :, z]), cmap="gray")
        for m, c in (("vent", "cyan"), ("cortex", "yellow"), ("infra", "magenta")):
            if reg[m][:, :, z].any():
                ax[j].contour(np.rot90(reg[m][:, :, z]), [0.5], colors=c, linewidths=0.6)
        if gt[:, :, z].any():
            ax[j].contour(np.rot90(gt[:, :, z]), [0.5], colors="red", linewidths=0.6)
        ax[j].set_axis_off()
    fig.suptitle(title + "  cyan ventricles, yellow cortex, magenta infratentorial, red lesions (FLAIR)")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def summarize(df, ref, base):
    small = df[df.size_mm3 <= SMALL_MM3]
    rows = []
    for (ds, loc), g in small.groupby(["dataset", "location"]):
        nf = g[g.model == ref].fold.nunique() or 1
        r = {"dataset": ds, "location": loc,
             "small_lesions": int(len(g[g.model == ref]) / nf)}
        for m, gm in g.groupby("model"):
            r[f"recall_{m}"] = gm.groupby("fold").detected.mean().mean()
        key = ["case", "fold", "lesion_id"]
        a = g[g.model == ref].set_index(key)
        b = g[g.model == base].set_index(key)
        common = a.index.intersection(b.index)
        r[f"recovered_by_{ref}_per_fold"] = float((a.loc[common].detected & ~b.loc[common].detected).sum()) / nf
        r[f"recovered_by_{base}_per_fold"] = float((~a.loc[common].detected & b.loc[common].detected).sum()) / nf
        rows.append(r)
    return pd.DataFrame(rows)


def run(a):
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
    gt_dir = f"{ROOT}/{RAW[a.dataset]}/labelsTs"
    cases = sorted(c for c in preds if os.path.isfile(f"{gt_dir}/{c}.nii.gz"))
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, "atlas_cache")
    os.makedirs(cache, exist_ok=True)
    qc = os.path.join(a.out, "qc") if a.qc else None
    if qc:
        os.makedirs(qc, exist_ok=True)
    parts = []
    for c in cases:
        reg = regions(a.dataset, c, cache, a.atlas_dir)
        d = process(a.dataset, c, preds[c], reg, f"{gt_dir}/{c}.nii.gz", qc)
        print(a.dataset, c, d[d.model == a.ref].drop_duplicates(["fold", "lesion_id"]).groupby("fold")
              .location.value_counts().groupby(level=1).mean().to_dict() if len(d) else "no lesions", flush=True)
        parts.append(d)
    df = pd.concat(parts)
    df.to_csv(os.path.join(a.out, f"{a.tag}_location_lesions.csv"), index=False)
    s = summarize(df, a.ref, a.base)
    s.to_csv(os.path.join(a.out, f"{a.tag}_location_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare-atlas")
    p.add_argument("--atlas-dir", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--dataset", choices=list(RAW), required=True)
    r.add_argument("--model", action="append", required=True, help="NAME=path with {fold}")
    r.add_argument("--folds", default="0,1,2,3,4")
    r.add_argument("--atlas-dir", required=True)
    r.add_argument("--ref", default="CATMIL")
    r.add_argument("--base", default="DiceCE")
    r.add_argument("--cache", default=None, help="folder for the warped atlas maps (default <out>/atlas_cache)")
    r.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "revision_2027-01"))
    r.add_argument("--qc", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prepare-atlas":
        prepare_atlas(a.atlas_dir)
    else:
        for f in ["mni152_t1_1mm.nii.gz"] + [f"{k}.nii.gz" for k in MAPS]:
            if not os.path.isfile(os.path.join(a.atlas_dir, f)):
                sys.exit(f"missing {f} in {a.atlas_dir}: run prepare-atlas first")
        run(a)


if __name__ == "__main__":
    main()
