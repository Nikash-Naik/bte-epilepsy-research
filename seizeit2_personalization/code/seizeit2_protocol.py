"""Shared protocol definitions for the SeizeIT2 time-ordered personalization study.

Implements Sections 3-5 of protocol/prereg.md (DRAFT). Constants here are protocol
parameters: changing them after the freeze is an exploratory deviation.

INPUT SCHEMAS (build these from the BIDS annotation files; one row each):

recordings.csv   patient_id, run, duration_s, montage
    run          integer run number (run order is chronological (author confirmed); gaps between runs unknown)
    duration_s   recordingDuration, in seconds
    montage      EEGMontage (electrode side) of that recording

seizures.csv     patient_id, run, onset_s, duration_s
    onset_s      seizure onset in seconds from the start of that recording
"""
from __future__ import annotations

import pandas as pd

KS = (1, 3, 5)
GAPS_H = (6, 12, 24)
PRIMARY_K = 3
PRIMARY_GAP_H = 6
N_FOLDS = 5
FOLD_SEED = 0
DONOR_SEEDS = (0, 1)
MASK_MARGIN_S = 60  # pilot-informed
BACKGROUND_PER_SEIZURE = 10  # pilot-informed
PATIENT_WEIGHT = 1  # pilot-informed


def load_inputs(recordings_path: str, seizures_path: str):
    rec = pd.read_csv(recordings_path)
    sz = pd.read_csv(seizures_path)
    for col in ("patient_id", "run", "duration_s", "montage"):
        if col not in rec.columns:
            raise ValueError(f"recordings.csv missing column {col}")
    for col in ("patient_id", "run", "onset_s", "duration_s"):
        if col not in sz.columns:
            raise ValueError(f"seizures.csv missing column {col}")
    rec = rec.sort_values(["patient_id", "run"]).reset_index(drop=True)
    if rec.duplicated(["patient_id", "run"]).any():
        raise ValueError("duplicate (patient_id, run) in recordings.csv")
    sz = sz.sort_values(["patient_id", "run", "onset_s"]).reset_index(drop=True)
    merged = sz.merge(rec[["patient_id", "run"]], on=["patient_id", "run"], how="left", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError("seizures.csv has a (patient_id, run) not in recordings.csv")
    return rec, sz


def patient_recordings(rec: pd.DataFrame, pid) -> pd.DataFrame:
    """One patient's recordings in run order, with cumulative recorded hours."""
    r = rec[rec["patient_id"] == pid].sort_values("run").copy()
    r["end_h"] = (r["duration_s"] / 3600.0).cumsum()
    r["start_h"] = r["end_h"] - r["duration_s"] / 3600.0
    return r.reset_index(drop=True)


def patient_seizures(sz: pd.DataFrame, pid) -> pd.DataFrame:
    s = sz[sz["patient_id"] == pid].sort_values(["run", "onset_s"]).reset_index(drop=True)
    s["seizure_no"] = range(1, len(s) + 1)
    return s


def personalization_period(r: pd.DataFrame, s: pd.DataFrame, k: int):
    """P_k: all recordings up to and including the one holding seizure k.
    Returns (pers_last_run, pers_end_h) or None if the patient has fewer than k seizures.
    Independent of the gap."""
    if len(s) < k:
        return None
    last_run = int(s.loc[s["seizure_no"] == k, "run"].iloc[0])
    row = r[r["run"] == last_run].iloc[0]
    return last_run, float(row["end_h"])


def masked_intervals(r, s, k: int, margin_s: float = MASK_MARGIN_S) -> pd.DataFrame:
    """Seizures after the k-th that lie inside P_k, widened by the margin.
    Columns: run, lo_s, hi_s (seconds from the start of that run)."""
    pp = personalization_period(r, s, k)
    if pp is None:
        return pd.DataFrame(columns=["run", "lo_s", "hi_s"])
    last_run, _ = pp
    m = s[(s["seizure_no"] > k) & (s["run"] <= last_run)]
    return pd.DataFrame(
        {
            "run": m["run"].to_numpy(),
            "lo_s": (m["onset_s"] - margin_s).to_numpy(),
            "hi_s": (m["onset_s"] + m["duration_s"] + margin_s).to_numpy(),
        }
    )


def compute_period(rec: pd.DataFrame, sz: pd.DataFrame, pid, k: int, gap_h: float) -> dict:
    """Confirmed protocol: gap from final P_k seizure end, exact mid-run test start.

    Times are cumulative recorded hours (not wall-clock hours).
    A seizure qualifies as a test seizure only if its onset is at/after test_start_h.
    """
    r = patient_recordings(rec, pid)
    s = patient_seizures(sz, pid)
    out = dict(
        patient_id=pid, k=k, gap_h=gap_h, eligible=False, reason="", n_seizures=len(s),
        montage=r["montage"].iloc[0] if len(r) else "",
        pers_first_run="", pers_last_run="", pers_end_h="",
        gap_anchor_h="", test_first_run="", test_last_run="",
        test_start_h="", test_end_h="", test_first_run_offset_s="",
        n_test_seizures=0,
    )
    pp = personalization_period(r, s, k)
    if len(s) < k + 1 or pp is None:
        out["reason"] = "fewer_than_k_plus_1_seizures"
        return out
    last_run, pers_end_h = pp
    out.update(pers_first_run=int(r["run"].iloc[0]),
               pers_last_run=last_run, pers_end_h=pers_end_h)

    # Include all seizures in the entire run containing seizure k, including masked ones.
    in_p = s[s["run"] <= last_run].merge(
        r[["run", "start_h"]], on="run", how="left", validate="many_to_one")
    seizure_ends_h = (in_p["start_h"] +
                      (in_p["onset_s"] + in_p["duration_s"]) / 3600.0)
    gap_anchor_h = float(seizure_ends_h.max())
    test_start_h = max(float(pers_end_h), gap_anchor_h + gap_h)
    out["gap_anchor_h"] = gap_anchor_h
    out["test_start_h"] = test_start_h

    # Include the run that CONTAINS the test boundary, not only later whole runs.
    test = r[r["end_h"] > test_start_h + 1e-9].copy()
    if test.empty:
        out["reason"] = "no_test_recording_after_gap"
        return out
    first = test.iloc[0]
    out.update(test_first_run=int(first["run"]),
               test_last_run=int(test["run"].iloc[-1]),
               test_first_run_offset_s=max(0.0, (test_start_h - float(first["start_h"])) * 3600),
               test_end_h=float(test["end_h"].iloc[-1]))

    # All personalization and test runs must have the identical montage, with
    # generalized treated as its own category (not an unknown or a wildcard).
    pers_runs = r[r["run"] <= last_run]
    if len(set(pers_runs["montage"]) | set(test["montage"])) != 1:
        out["reason"] = "electrode_side_changed"
        return out

    test_sz = s.merge(r[["run", "start_h"]], on="run", how="left", validate="many_to_one")
    test_sz = test_sz[test_sz["run"].isin(test["run"])]
    test_sz = test_sz[(test_sz["start_h"] + test_sz["onset_s"] / 3600.0)
                      >= test_start_h - 1e-9]
    out["n_test_seizures"] = len(test_sz)
    if test_sz.empty:
        out["reason"] = "no_test_seizure_after_gap"
        return out
    out["eligible"] = True
    return out


def patient_side(rec: pd.DataFrame, pid) -> str:
    """Electrode side used for stratification and donor matching: montage of the first run."""
    return patient_recordings(rec, pid)["montage"].iloc[0]
