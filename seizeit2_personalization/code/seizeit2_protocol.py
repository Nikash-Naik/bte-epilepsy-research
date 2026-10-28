"""Shared protocol definitions for the SeizeIT2 time-ordered personalization study.

Implements Sections 3-5 of protocol/prereg.md (DRAFT). Constants here are protocol
parameters: changing them after the freeze is an exploratory deviation.

INPUT SCHEMAS (build these from the BIDS annotation files; one row each):

recordings.csv   patient_id, run, duration_s, montage
    run          integer run number (run order is assumed to be time order; UNCONFIRMED)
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
    """Protocol Sections 3-4 for one (patient, k, gap)."""
    r = patient_recordings(rec, pid)
    s = patient_seizures(sz, pid)
    out = dict(
        patient_id=pid, k=k, gap_h=gap_h, eligible=False, reason="", n_seizures=len(s),
        montage=r["montage"].iloc[0] if len(r) else "",
        pers_first_run="", pers_last_run="", pers_end_h="",
        test_first_run="", test_last_run="", test_start_h="", test_end_h="",
        n_test_seizures=0,
    )
    pp = personalization_period(r, s, k)
    if len(s) < k + 1 or pp is None:
        out["reason"] = "fewer_than_k_plus_1_seizures"
        return out
    last_run, pers_end_h = pp
    out.update(pers_first_run=int(r["run"].iloc[0]), pers_last_run=last_run, pers_end_h=pers_end_h)
    test = r[r["start_h"] >= pers_end_h + gap_h - 1e-9]
    if test.empty:
        out["reason"] = "no_test_recording_after_gap"
        return out
    out.update(
        test_first_run=int(test["run"].iloc[0]), test_last_run=int(test["run"].iloc[-1]),
        test_start_h=float(test["start_h"].iloc[0]), test_end_h=float(test["end_h"].iloc[-1]),
    )
    n_test = int(s["run"].isin(test["run"]).sum())
    out["n_test_seizures"] = n_test
    if n_test == 0:
        out["reason"] = "no_test_seizure_after_gap"
        return out
    pers_runs = r[r["run"] <= last_run]["montage"]
    if set(pers_runs) | set(test["montage"]) != {pers_runs.iloc[0]}:
        out["reason"] = "electrode_side_changed"
        return out
    out["eligible"] = True
    return out


def patient_side(rec: pd.DataFrame, pid) -> str:
    """Electrode side used for stratification and donor matching: montage of the first run."""
    return patient_recordings(rec, pid)["montage"].iloc[0]
