"""Nested, automated choice of the patient weight w (amendment v1.1 A4b). Output stays sealed.

For each outer fold f, w_f is chosen by rehearsing personalization on the k=3 (6 h) eligible
patients of the OTHER folds; the test patients of fold f never contribute. The rehearsal results
include primary-43 test windows, so this script prints ONLY the chosen w per fold. Rehearsal gains
stay sealed until primary scoring is complete (--unseal is for after unblinding).

Input (written by the personalization pipeline), one row per (outer_fold, patient, w):
    outer_fold, patient_id, patient_fold, w, generic_excluded_folds, auroc_generic, auroc_personalized
  generic_excluded_folds: the folds left out of that rehearsal patient's generic model, as
  "a;b" (must be exactly {outer_fold, patient_fold}: the 3-fold nested generic model).

Rule: w_f = argmax over W = {1, 5, 10, 20} of the mean over rehearsal patients of
(auroc_personalized - auroc_generic); ties (|diff| <= 1e-12) go to the smaller w.

Usage (from seizeit2_personalization/):
    python code/select_w.py --rehearsal w_rehearsal.csv --splits splits_exact --out w_selection.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

W_GRID = (1, 5, 10, 20)
K, GAP = 3, 6
TIE = 1e-12


def rehearsal_patients(splits: Path) -> pd.DataFrame:
    p = pd.read_csv(splits / "periods_k.csv")
    el = p[(p.k == K) & (p.gap_h == GAP) & (p.eligible.astype(str).str.lower() == "true")]
    f = pd.read_csv(splits / "folds.csv")
    return f[f.patient_id.isin(el.patient_id)][["patient_id", "fold"]]


def validate(r: pd.DataFrame, splits: Path) -> None:
    need = {"outer_fold", "patient_id", "patient_fold", "w", "generic_excluded_folds",
            "auroc_generic", "auroc_personalized"}
    missing = need - set(r.columns)
    assert not missing, f"rehearsal file missing columns {sorted(missing)}"
    assert not r[list(need)].isna().any().any(), "missing values"
    elig = rehearsal_patients(splits)
    fold_of = dict(zip(elig.patient_id, elig.fold))
    folds = pd.read_csv(splits / "folds.csv")
    all_folds = sorted(folds.fold.unique())

    unknown = sorted(set(r.patient_id) - set(fold_of))
    assert not unknown, f"rehearsal patients not eligible at k={K}, {GAP} h: {unknown[:5]}"
    assert (r.patient_id.map(fold_of) == r.patient_fold).all(), "patient_fold disagrees with folds.csv"
    same = r[r.patient_fold == r.outer_fold]
    assert same.empty, f"outer-fold patient used in its own fold's rehearsal: {same.patient_id.unique()[:5]}"
    excl = r.generic_excluded_folds.astype(str).map(lambda s: frozenset(int(x) for x in s.split(";") if x != ""))
    want = [frozenset({int(a), int(b)}) for a, b in zip(r.outer_fold, r.patient_fold)]
    bad = r[[e != w for e, w in zip(excl, want)]]
    assert bad.empty, ("rehearsal generic model must exclude exactly the outer fold and the rehearsal "
                       f"patient's fold; {len(bad)} rows do not")
    assert set(r.w.astype(int)) <= set(W_GRID), f"w outside grid {W_GRID}"
    assert not r.duplicated(["outer_fold", "patient_id", "w"]).any(), "duplicate rows"
    # the generic AUROC must not depend on w (same generic model, same windows)
    spread = r.groupby(["outer_fold", "patient_id"]).auroc_generic.agg(lambda s: s.max() - s.min())
    assert (spread <= 1e-12).all(), "auroc_generic varies across w for the same rehearsal patient"
    # completeness: every eligible patient outside fold f, at every w
    for f in all_folds:
        exp = {p for p, g in fold_of.items() if g != f}
        sub = r[r.outer_fold == f]
        got = set(sub.patient_id)
        assert got == exp, f"fold {f}: rehearsal patients incomplete ({len(got)} of {len(exp)})"
        n_w = sub.groupby("patient_id").w.nunique()
        assert (n_w == len(W_GRID)).all(), f"fold {f}: not every patient has all of {W_GRID}"


def choose(r: pd.DataFrame) -> dict:
    r = r.assign(gain=r.auroc_personalized - r.auroc_generic)
    out = {}
    for f, sub in r.groupby("outer_fold"):
        means = sub.groupby("w").gain.mean().reindex(W_GRID)
        best = means.max()
        out[int(f)] = {"w": int(min(w for w in W_GRID if means[w] >= best - TIE)),
                       "n_rehearsal_patients": int(sub.patient_id.nunique()),
                       "_means": {int(w): float(m) for w, m in means.items()}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--unseal", action="store_true", help="also print mean rehearsal gains (after unblinding only)")
    a = ap.parse_args()
    r = pd.read_csv(a.rehearsal)
    validate(r, a.splits)
    sel = choose(r)
    sealed = {"rule": f"per outer fold: argmax mean AUROC gain over w in {list(W_GRID)} at k={K}, gap {GAP} h; "
                      "ties to smaller w; nested 3-fold generic models",
              "rehearsal_sha256": hashlib.sha256(a.rehearsal.read_bytes()).hexdigest(),
              "w_by_fold": {f: v["w"] for f, v in sel.items()},
              "n_rehearsal_patients_by_fold": {f: v["n_rehearsal_patients"] for f, v in sel.items()},
              "sealed": not a.unseal}
    if a.unseal:
        sealed["mean_gain_by_fold_and_w"] = {f: v["_means"] for f, v in sel.items()}
    a.out.write_text(json.dumps(sealed, indent=2) + "\n")
    print(json.dumps({k: sealed[k] for k in ("w_by_fold", "n_rehearsal_patients_by_fold", "rehearsal_sha256")}, indent=2))


if __name__ == "__main__":
    main()
