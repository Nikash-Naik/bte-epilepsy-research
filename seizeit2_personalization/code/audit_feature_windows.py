"""Audit the shared feature windows against the frozen window and label definitions (prereg v1.0
Section 14 gate: "QC masks and window labels are verified against the frozen definitions").

Reads only patient, run, start_s, label from each features/<sub>.parquet. No model, no scores.
Checks per window (2 s, 1 s step, built within runs):
  W1 window lies inside its run (start_s >= 0, start_s + 2 <= duration)
  W2 start_s is an integer second (1 s step from 0)
  W3 label 1  <=> window fully inside an annotated seizure
  W4 label 0  =>  window does not overlap any seizure (partial windows must have been dropped)
  W5 no duplicate (run, start_s)
Reports per patient: windows kept vs possible (sum of duration - 1), i.e. QC + partial-window
drops, and whether each of the first 5 seizures still has >= 1 seizure window (needed for k <= 5).

Usage (from seizeit2_personalization/):
    python code/audit_feature_windows.py --features DIR [DIR ...] \
        --recordings data_summary/recordings_exact.csv --seizures data_summary/seizures.csv \
        --out validation/feature_window_audit.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

WIN = 2.0


def audit_patient(df: pd.DataFrame, rec: pd.DataFrame, sz: pd.DataFrame) -> dict:
    out = {"n_windows": len(df), "n_seizure_windows": int((df.label == 1).sum())}
    dur = rec.set_index("run").duration_s
    d = df.run.map(dur)
    out["W1_outside_run"] = int((d.isna() | (df.start_s < 0) | (df.start_s + WIN > d + 1e-6)).sum())
    out["W2_non_integer_start"] = int((df.start_s != np.round(df.start_s)).sum())
    out["W5_duplicates"] = int(df.duplicated(["run", "start_s"]).sum())
    inside = np.zeros(len(df), bool)
    overlap = np.zeros(len(df), bool)
    first_k_has_window = []
    s_sorted = sz.sort_values(["run", "onset_s"]).reset_index(drop=True)
    for i, z in s_sorted.iterrows():
        m = (df.run == z.run).to_numpy()
        st = df.start_s.to_numpy()
        lo, hi = z.onset_s, z.onset_s + z.duration_s
        full = m & (st >= lo - 1e-9) & (st + WIN <= hi + 1e-9)
        inside |= full
        overlap |= m & (st < hi) & (st + WIN > lo)
        if i < 5:
            first_k_has_window.append(bool((full & (df.label == 1).to_numpy()).any()))
    lab = df.label.to_numpy()
    out["W3_label1_not_inside"] = int(((lab == 1) & ~inside).sum())
    out["W3_inside_not_label1"] = int((inside & (lab != 1)).sum())
    out["W4_label0_overlaps_seizure"] = int(((lab == 0) & overlap).sum())
    out["W_other_labels"] = int((~np.isin(lab, [0, 1])).sum())
    possible = int((rec.duration_s - 1).clip(lower=0).sum())
    out["possible_windows"] = possible
    out["dropped_windows"] = possible - len(df)
    out["n_seizures"] = len(sz)
    out["first5_seizures_with_window"] = "".join("1" if x else "0" for x in first_k_has_window)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--seizures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rec = pd.read_csv(a.recordings)
    sz = pd.read_csv(a.seizures)
    files = sorted(f for d in a.features for f in d.glob("sub-*.parquet"))
    rows = []
    for f in files:
        pid = f.stem
        df = pd.read_parquet(f, columns=["patient", "run", "start_s", "label"])
        assert (df.patient.astype(str) == pid).all() or (df.patient.astype(str).str.zfill(3) == pid[4:]).all(), \
            f"{f}: patient column does not match file name"
        r = audit_patient(df, rec[rec.patient_id == pid], sz[sz.patient_id == pid])
        rows.append({"patient_id": pid, **r})
        bad = {k: v for k, v in r.items() if k.startswith("W") and v}
        print(pid, "OK" if not bad else f"PROBLEMS {bad}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(a.out, index=False)
    wcols = [c for c in res.columns if c.startswith("W")]
    print("\nTOTAL windows", int(res.n_windows.sum()), "seizure windows", int(res.n_seizure_windows.sum()),
          "dropped", int(res.dropped_windows.sum()), "of", int(res.possible_windows.sum()))
    print("violations:", {c: int(res[c].sum()) for c in wcols})
    print("patients:", len(res))


if __name__ == "__main__":
    main()
