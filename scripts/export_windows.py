"""Export raw windows in the agreed .npz format (one file per patient).

Usage: python scripts/export_windows.py --out DIR [--subsample] 001 120 ...
  --subsample   keep only the fixed 10:1 background subsample (generic training data)
  --count-only  print window counts without writing files (to compare with Tanishq's reference)
Each file holds X (n, 2, 400) float32, run, start_s, label, ch_names. Existing files are skipped,
so an interrupted run resumes where it stopped.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from annotations import DATA as ANNOT, load_runs  # noqa: E402
from official_windows import background_subsample, run_windows  # noqa: E402

EDF_ROOT = ANNOT.parent / "data" / "ds005873"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("patients", nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--subsample", action="store_true")
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--edf-root", type=Path, default=EDF_ROOT)
    args = ap.parse_args()
    runs = load_runs()

    for p in args.patients:
        dest = args.out / f"sub-{p}.npz" if args.out else None
        if dest is not None and dest.exists() and not args.count_only:
            print(f"skip sub-{p} (exists)", flush=True)
            continue
        Xs, tables, ch_names = [], [], None
        for r in runs[runs["patient"] == p].itertuples():  # integer run order
            edf = args.edf_root / Path(r.events_file).relative_to(ANNOT).with_name(
                Path(r.events_file).name.replace("_events.tsv", "_eeg.edf"))
            X, table, ch_names = run_windows(edf, pd.read_csv(r.events_file, sep="\t"), r.run)
            Xs.append(X)
            tables.append(table)
        X, table = np.concatenate(Xs), pd.concat(tables, ignore_index=True)
        print(f"sub-{p}: {len(table)} windows, {int(table.label.sum())} seizure windows", flush=True)
        if args.count_only:
            continue
        if args.subsample:
            idx = background_subsample(table, p)
            X, table = X[idx], table.iloc[idx].reset_index(drop=True)
        args.out.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, X=X, run=table.run.to_numpy(), start_s=table.start_s.to_numpy(),
                 label=table.label.to_numpy(), ch_names=np.array(ch_names))
        tmp.rename(dest)


if __name__ == "__main__":
    main()
