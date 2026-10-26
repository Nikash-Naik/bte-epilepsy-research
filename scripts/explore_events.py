"""Step 1 of the pilot-patient list: look at the SeizeIT2 annotations before building anything.

Read-only. Prints what columns exist, which event types occur, where the run number
and electrode side live, and whether recordingDuration is constant within a file.
"""
import glob
import json
import re
from pathlib import Path

import pandas as pd

DATA = Path.home() / "algoverse research" / "ds005873"


def load_events() -> pd.DataFrame:
    """Every EEG events.tsv as one table, tagged with patient, run and source file."""
    files = sorted(glob.glob(str(DATA / "sub-*" / "ses-*" / "eeg" / "*_events.tsv")))
    frames = []
    for f in files:
        name = Path(f).name
        df = pd.read_csv(f, sep="\t")
        df["file"] = name
        df["patient"] = re.search(r"sub-(\d+)", name).group(1)
        df["run"] = int(re.search(r"run-(\d+)", name).group(1))
        frames.append(df)
    print(f"events files: {len(files)}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ev = load_events()

    print("\n== Columns ==")
    print(ev.columns.tolist())
    print(f"rows: {len(ev)}  patients: {ev['patient'].nunique()}")

    print("\n== eventType counts ==")
    print(ev["eventType"].value_counts().to_string())

    print("\n== eventType definitions (events.json) ==")
    defs = json.loads((DATA / "events.json").read_text())
    print(json.dumps(defs.get("eventType", defs), indent=1)[:3000])

    print("\n== Is recordingDuration constant within each file? ==")
    per_file = ev.groupby("file")["recordingDuration"].nunique()
    print(f"files with more than one value: {(per_file > 1).sum()} of {len(per_file)}")

    print("\n== Where is the electrode side? (one EEG sidecar .json) ==")
    sidecar = sorted(glob.glob(str(DATA / "sub-001" / "ses-01" / "eeg" / "*_eeg.json")))[0]
    meta = json.loads(Path(sidecar).read_text())
    print(Path(sidecar).name)
    for key, value in meta.items():
        if "montage" in key.lower() or "channel" in key.lower() or "placement" in key.lower():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
