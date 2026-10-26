"""Load SeizeIT2 annotations into per-run and per-seizure tables on a recorded-hours timeline.

Times are in seconds of *recorded* EEG: runs are laid end to end in run-number order,
so a seizure's absolute time is the summed recordingDuration of earlier runs plus its
onset within its own run. Clock time between runs is unknown and never used.
"""
import json
import re
from pathlib import Path

import pandas as pd

DATA = Path.home() / "algoverse research" / "ds005873"


def is_seizure(event_type: str) -> bool:
    """Seizure definition: every eventType code in the sz_* family (see events.json)."""
    return str(event_type).startswith("sz")


def load_runs(data: Path = DATA) -> pd.DataFrame:
    """One row per EEG run: patient, run, duration (s), electrode side, cumulative start (s)."""
    rows = []
    for sidecar in sorted(data.glob("sub-*/ses-*/eeg/*_eeg.json")):
        meta = json.loads(sidecar.read_text())
        rows.append({
            "patient": re.search(r"sub-(\d+)", sidecar.name).group(1),
            "run": int(re.search(r"run-(\d+)", sidecar.name).group(1)),
            "duration_s": float(meta["RecordingDuration"]),
            "side": meta.get("EEGMontage"),
            "events_file": str(sidecar).replace("_eeg.json", "_events.tsv"),
        })
    runs = pd.DataFrame(rows).sort_values(["patient", "run"], ignore_index=True)
    runs["start_s"] = runs.groupby("patient")["duration_s"].cumsum() - runs["duration_s"]
    runs["end_s"] = runs["start_s"] + runs["duration_s"]
    return runs


def load_seizures(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per seizure, with onset/end inside its run and on the patient's recorded timeline."""
    frames = []
    for run in runs.itertuples():
        ev = pd.read_csv(run.events_file, sep="\t")
        sz = ev[ev["eventType"].map(is_seizure)].copy()
        sz["patient"], sz["run"], sz["run_start_s"] = run.patient, run.run, run.start_s
        sz["tsv_recording_s"] = ev["recordingDuration"].iloc[0] if len(ev) else None
        frames.append(sz)
    sz = pd.concat(frames, ignore_index=True)
    sz["abs_onset_s"] = sz["run_start_s"] + sz["onset"]
    sz["abs_end_s"] = sz["abs_onset_s"] + sz["duration"]
    sz = sz.sort_values(["patient", "abs_onset_s"], ignore_index=True)
    sz["n"] = sz.groupby("patient").cumcount() + 1  # 1-based seizure number in run order
    cols = ["patient", "n", "run", "onset", "duration", "eventType",
            "abs_onset_s", "abs_end_s", "tsv_recording_s"]
    return sz[cols]
