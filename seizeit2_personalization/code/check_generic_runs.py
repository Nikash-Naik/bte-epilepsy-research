"""Leak check for generic-model training runs (LightGBM and CBraMod probe).

Input: a consumed-window manifest written by the training code, one row per window actually used
to fit each fold's generic model:
    fold, patient_id, run, start_s[, label]
(`fold` = the held-out fold of that generic model; `start_s` = window start within the run; 2 s windows.)

Checks
  G1 fold isolation      no window comes from a patient in the held-out fold
  G2 coverage            every patient outside the held-out fold contributes windows (warning only)
  G3 run bounds          every window lies inside its run
  G4 test-period rule    strict:      no window overlaps ANY patient's earliest test period
                                      (min test start over all eligible k/gap rows in periods_k.csv)
                         per-patient: reported only; G1 already guarantees a patient's own test
                                      period never trains their own generic model
                         (docs/decisions.md W2-1; prereg v1.0 Section 10.2 wording is strict)

Usage (from seizeit2_personalization/):
    python code/check_generic_runs.py --consumed consumed.csv.gz --mode strict \
        --recordings data_summary/recordings_exact.csv --splits splits_exact --out validation/generic_X.json
Exit 0 = all PASS, 1 = any FAIL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WIN_S = 2.0


def norm_id(p) -> str:
    s = str(p)
    return s if s.startswith("sub-") else f"sub-{s.zfill(3)}"


def earliest_test_start_s(periods: pd.DataFrame) -> pd.Series:
    el = periods[periods["eligible"].astype(str).str.lower() == "true"]
    return el.groupby("patient_id")["test_start_h"].min() * 3600.0


def run_table(rec: pd.DataFrame) -> pd.DataFrame:
    rec = rec.copy()
    rec["run"] = rec["run"].astype(int)
    rec = rec.sort_values(["patient_id", "run"])
    rec["run_start_s"] = rec.groupby("patient_id")["duration_s"].cumsum() - rec["duration_s"]
    return rec[["patient_id", "run", "duration_s", "run_start_s"]]


def check(consumed: pd.DataFrame, folds: pd.DataFrame, periods: pd.DataFrame,
          rec: pd.DataFrame, mode: str) -> dict:
    c = consumed.copy()
    c["patient_id"] = c["patient_id"].map(norm_id)
    c["fold"] = c["fold"].astype(int)
    c["run"] = c["run"].astype(int)
    fold_of = dict(zip(folds["patient_id"], folds["fold"].astype(int)))
    out: dict = {"mode": mode, "n_windows": int(len(c)), "checks": {}}

    unknown = sorted(set(c["patient_id"]) - set(fold_of))
    c["patient_fold"] = c["patient_id"].map(fold_of)
    bad = c[c["patient_fold"] == c["fold"]]
    out["checks"]["G1 fold isolation"] = {
        "status": "PASS" if bad.empty and not unknown else "FAIL",
        "n_violations": int(len(bad)), "unknown_patients": unknown,
        "examples": bad[["fold", "patient_id", "run", "start_s"]].head(5).to_dict("records"),
    }

    missing = {}
    for f in sorted(c["fold"].unique()):
        expected = {p for p, g in fold_of.items() if g != f}
        got = set(c.loc[c["fold"] == f, "patient_id"])
        if expected - got:
            missing[int(f)] = sorted(expected - got)
    out["checks"]["G2 coverage"] = {"status": "PASS" if not missing else "WARN",
                                   "folds_present": sorted(int(f) for f in c["fold"].unique()),
                                   "missing_training_patients": missing}

    rt = run_table(rec)
    c = c.merge(rt, on=["patient_id", "run"], how="left", validate="many_to_one")
    oob = c[c["duration_s"].isna() | (c["start_s"] < 0) | (c["start_s"] + WIN_S > c["duration_s"] + 1e-6)]
    out["checks"]["G3 run bounds"] = {"status": "PASS" if oob.empty else "FAIL",
                                     "n_violations": int(len(oob)),
                                     "examples": oob[["patient_id", "run", "start_s"]].head(5).to_dict("records")}

    cut = earliest_test_start_s(periods)
    c["test_start_s"] = c["patient_id"].map(cut)
    abs_end = c["run_start_s"] + c["start_s"] + WIN_S
    in_test = c[c["test_start_s"].notna() & (abs_end > c["test_start_s"] + 1e-6)]
    per_patient = in_test.groupby("patient_id").size().sort_values(ascending=False)
    g4 = {"n_test_period_windows": int(len(in_test)),
          "n_patients": int(per_patient.size),
          "n_test_period_seizure_windows": int(in_test["label"].sum()) if "label" in in_test else None,
          "top_patients": per_patient.head(10).astype(int).to_dict()}
    if mode == "strict":
        g4["status"] = "PASS" if in_test.empty else "FAIL"
    else:
        g4["status"] = "PASS (per-patient rule; own test periods excluded by G1)"
    out["checks"]["G4 test-period rule"] = g4

    out["overall"] = "FAIL" if any(str(v["status"]).startswith("FAIL")
                                   for v in out["checks"].values()) else "PASS"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--consumed", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=["strict", "per-patient"])
    ap.add_argument("--recordings", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = check(pd.read_csv(a.consumed), pd.read_csv(a.splits / "folds.csv"),
                pd.read_csv(a.splits / "periods_k.csv"), pd.read_csv(a.recordings), a.mode)
    res["inputs"] = {"consumed": str(a.consumed), "splits": str(a.splits), "recordings": str(a.recordings)}
    text = json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    raise SystemExit(1 if res["overall"] == "FAIL" else 0)


if __name__ == "__main__":
    main()
