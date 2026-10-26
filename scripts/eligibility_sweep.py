"""Count eligible patients under every combination of readings and compare with the proposal.

Proposal targets: 43 at k=3 and 28 at k=5 (6 h gap); 37 at k=3/12 h; 27 at k=3/24 h.
Prints one line per reading; readings that hit all four targets are marked with *.
Read-only except for writing results/eligibility_sweep.csv.
"""
import itertools
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from annotations import load_runs, load_seizures  # noqa: E402
from eligibility import Reading, eligible_patients  # noqa: E402

SETTINGS = {"k1_6h": (1, 6), "k3_6h": (3, 6), "k5_6h": (5, 6), "k3_12h": (3, 12), "k3_24h": (3, 24)}
TARGETS = {"k3_6h": 43, "k5_6h": 28, "k3_12h": 37, "k3_24h": 27}


def main() -> None:
    runs = load_runs()
    sz = load_seizures(runs)
    rows = []
    for anchor, test_start, side in itertools.product(
        ["k_onset", "k_end", "last_end", "run_end"], ["exact", "next_run"], ["ignore", "seizures", "all_runs"]
    ):
        r = Reading(anchor, test_start, side)
        counts = {name: len(eligible_patients(runs, sz, k, g, r)) for name, (k, g) in SETTINGS.items()}
        hits = sum(counts[n] == t for n, t in TARGETS.items())
        rows.append({"anchor": anchor, "test_start": test_start, "side": side, **counts, "targets_hit": hits})
    df = pd.DataFrame(rows).sort_values("targets_hit", ascending=False)
    print("targets:", TARGETS)
    print(df.to_string(index=False))
    df.to_csv(REPO / "results" / "eligibility_sweep.csv", index=False)


if __name__ == "__main__":
    main()
