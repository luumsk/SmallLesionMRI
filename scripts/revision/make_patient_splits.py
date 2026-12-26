"""Patient-grouped 5-fold split for nnU-Net, and a leakage check for any split file.

The original MSLesSeg split (nnU-Net default) assigned scans, not patients, to folds, so
timepoints of 21 of the 47 cross-validation patients fell into different folds. This script
keeps all timepoints of a patient in one fold and balances the folds by number of scans.

The assignment is deterministic: patients are shuffled with a fixed seed, sorted by number of
scans (most first, stable), and each is put into the fold with the fewest scans so far (ties:
fewest patients, then lowest fold index).

Usage (standard library only):
  # build the grouped split from the case identifiers of an existing split file
  python make_patient_splits.py build --from-split OLD/splits_final.json --out NEW.json
  # same, from Table S3 (cross-validation rows), used to create splits/ in the repository
  python make_patient_splits.py build --from-table-s3 TableS3_cv_per_scan.csv --out NEW.json
  # report patients whose scans are in more than one validation fold
  python make_patient_splits.py check SPLIT.json
  # check that two split files are identical
  python make_patient_splits.py same A.json B.json
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict

N_FOLDS = 5
SEED = 12345


def patient_of(case):
    """P12_T3 -> P12 (MSLesSeg timepoints); identifiers without _T<n> are their own patient."""
    m = re.match(r"^(.+)_T\d+$", case)
    return m.group(1) if m else case


def keys_from_split(path):
    splits = json.load(open(path))
    keys = set()
    for s in splits:
        keys |= set(s["train"]) | set(s["val"])
    return sorted(keys)


def keys_from_table_s3(path):
    rows = csv.DictReader(open(path))
    return sorted({r["case_id"] for r in rows if r["split"] == "cross-validation"})


def build(keys):
    by_patient = defaultdict(list)
    for k in keys:
        by_patient[patient_of(k)].append(k)
    patients = sorted(by_patient)
    random.Random(SEED).shuffle(patients)
    patients.sort(key=lambda p: -len(by_patient[p]))  # stable: shuffled order kept within ties
    folds = [[] for _ in range(N_FOLDS)]
    n_scans = [0] * N_FOLDS
    for p in patients:
        f = min(range(N_FOLDS), key=lambda i: (n_scans[i], len(folds[i]), i))
        folds[f].append(p)
        n_scans[f] += len(by_patient[p])
    val = [sorted(k for p in folds[f] for k in by_patient[p]) for f in range(N_FOLDS)]
    return [{"train": sorted(k for g in range(N_FOLDS) if g != f for k in val[g]), "val": val[f]}
            for f in range(N_FOLDS)]


def check(splits, quiet=False):
    """Return the patients whose scans appear in more than one validation fold."""
    where = defaultdict(set)
    keys_all = set()
    for f, s in enumerate(splits):
        assert not set(s["train"]) & set(s["val"]), f"fold {f}: a case is in train and val"
        keys_all |= set(s["train"]) | set(s["val"])
        for k in s["val"]:
            where[patient_of(k)].add(f)
        # a patient in this fold's validation must not appear in its training set
        val_p = {patient_of(k) for k in s["val"]}
        tr_p = {patient_of(k) for k in s["train"]}
        if val_p & tr_p and not quiet:
            print(f"fold {f}: {len(val_p & tr_p)} patients in both train and val: {sorted(val_p & tr_p)}")
    val_keys = [k for s in splits for k in s["val"]]
    assert len(val_keys) == len(set(val_keys)) == len(keys_all), "every case must be validated exactly once"
    bad = {p: sorted(f) for p, f in where.items() if len(f) > 1}
    if not quiet:
        print(f"{len(keys_all)} cases, {len(where)} patients, {len(splits)} folds")
        for f, s in enumerate(splits):
            print(f"  fold {f}: val {len(s['val'])} scans / {len({patient_of(k) for k in s['val']})} patients, "
                  f"train {len(s['train'])} scans")
        print(f"patients with scans in more than one fold: {len(bad)}")
        for p, f in sorted(bad.items()):
            print(f"  {p}: folds {f}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-split")
    src.add_argument("--from-table-s3")
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("split")
    s = sub.add_parser("same")
    s.add_argument("a")
    s.add_argument("b")
    a = ap.parse_args()

    if a.cmd == "build":
        keys = keys_from_split(a.from_split) if a.from_split else keys_from_table_s3(a.from_table_s3)
        splits = build(keys)
        if check(splits):
            sys.exit("BUG: grouped split still has patients in more than one fold")
        with open(a.out, "w") as fh:
            json.dump(splits, fh, indent=2)
        print(f"written {a.out}")
    elif a.cmd == "check":
        bad = check(json.load(open(a.split)))
        sys.exit(1 if bad else 0)
    else:
        same = json.load(open(a.a)) == json.load(open(a.b))
        print("identical" if same else "DIFFERENT")
        sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
