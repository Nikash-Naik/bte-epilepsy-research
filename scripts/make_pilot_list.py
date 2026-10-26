"""Write results/pilot_patients.csv: patients never eligible at k=1 (6 h gap) under the agreed rule.

These are the only patients the day-3 smoke test and linear probe may touch. Every stricter
setting (k=3, k=5, 12 h, 24 h) is a subset of k=1, so this keeps the pilot clear of all of them.
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from annotations import load_runs, load_seizures  # noqa: E402
from eligibility import Reading, eligible_patients  # noqa: E402


def main() -> None:
    runs = load_runs()
    sz = load_seizures(runs)
    eligible_k1 = set(eligible_patients(runs, sz, k=1, gap_h=6, r=Reading()))
    per_patient = runs.groupby("patient").agg(
        recorded_h=("duration_s", lambda s: round(s.sum() / 3600, 1)),
        montage=("side", lambda s: "/".join(sorted(set(s)))),
    )
    per_patient["n_seizures"] = sz.groupby("patient").size()
    pilots = per_patient[~per_patient.index.isin(eligible_k1) & (per_patient["n_seizures"] >= 1)]
    pilots = pilots.reset_index()[["patient", "n_seizures", "recorded_h", "montage"]]
    pilots.to_csv(REPO / "results" / "pilot_patients.csv", index=False)
    print(f"{len(pilots)} pilot patients written")
    print(pilots["montage"].value_counts().to_string())
    print("seizure counts:", pilots["n_seizures"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
