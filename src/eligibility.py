"""Eligibility at k, with each ambiguous reading of the proposal exposed as an option.

Proposal rule: at least k+1 seizures; the personalization period is every run up to and
including the one holding seizure k; the test period is every later run, starting after
>= gap recorded hours following the last personalization-period seizure; at least one
seizure in the test period; same electrode side (EEGMontage) in both periods.

Options (the readings a person must choose between, see docs/eligibility.md):
  anchor      where the gap is measured from:
                "k_onset"   onset of seizure k
                "k_end"     end of seizure k
                "last_end"  end of the last seizure in the personalization runs
                            (later seizures in seizure k's run are masked but still there)
                "run_end"   end of the run holding seizure k
  test_start  "exact"     the test period starts at anchor + gap, even mid-run
              "next_run"  it starts at the first whole run beginning at or after anchor + gap
  side        "ignore"    no electrode-side check
              "seizures"  run of seizure k and run of some test seizure share a side
              "all_runs"  every run in both periods has one side
"""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Reading:
    """Defaults are the team-confirmed rule (2026-10-26), which reproduces 43/28/37/27."""
    anchor: str = "last_end"
    test_start: str = "exact"
    side: str = "all_runs"


def is_eligible(runs: pd.DataFrame, sz: pd.DataFrame, k: int, gap_h: float, r: Reading) -> bool:
    """runs, sz: one patient's rows from annotations.load_runs / load_seizures."""
    return test_start(runs, sz, k, gap_h, r) is not None


def test_start(runs: pd.DataFrame, sz: pd.DataFrame, k: int, gap_h: float, r: Reading = Reading()) -> float | None:
    """Recorded-time second at which the test period starts, or None if the patient is ineligible.

    The start is max(end of the run holding seizure k, gap mark) for the exact reading.
    """
    if len(sz) < k + 1:
        return None
    sz = sz.sort_values("abs_onset_s")
    kth = sz.iloc[k - 1]
    pers_run = kth["run"]
    pers_runs = runs[runs["run"] <= pers_run]
    in_pers = sz[sz["run"] <= pers_run]

    anchor = {
        "k_onset": kth["abs_onset_s"],
        "k_end": kth["abs_end_s"],
        "last_end": in_pers["abs_end_s"].max(),
        "run_end": pers_runs["end_s"].max(),
    }[r.anchor]
    gap_end = anchor + gap_h * 3600

    later_runs = runs[runs["run"] > pers_run]
    if r.test_start == "exact":
        start = gap_end
    else:
        eligible_starts = later_runs.loc[later_runs["start_s"] >= gap_end, "start_s"]
        if eligible_starts.empty:
            return None
        start = eligible_starts.min()
    start = max(start, pers_runs["end_s"].max())
    test_runs = later_runs[later_runs["end_s"] > start]
    test_sz = sz[(sz["run"] > pers_run) & (sz["abs_onset_s"] >= start)]
    if test_sz.empty:
        return None

    side_of = runs.set_index("run")["side"]
    if r.side == "seizures":
        ok = bool((test_sz["run"].map(side_of) == side_of[pers_run]).any())
    elif r.side == "all_runs":
        ok = pd.concat([pers_runs["side"], test_runs["side"]]).nunique() == 1
    else:
        ok = True
    return float(start) if ok else None


def eligible_patients(runs: pd.DataFrame, sz: pd.DataFrame, k: int, gap_h: float, r: Reading) -> list[str]:
    out = []
    for patient, p_runs in runs.groupby("patient"):
        if is_eligible(p_runs, sz[sz["patient"] == patient], k, gap_h, r):
            out.append(patient)
    return out
