"""Independent spot-check of a generic A7 fold cut-off: hours, A6 recount at the chosen cut-offs,
and a dense scan of lower cut-offs (each must exceed the cap if the chosen one is the minimum).
Uses only training-fold background windows (generic_trainfold_scores); no test-period data."""
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

src, scores_dir, fold = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
claimed = {1: float(sys.argv[4]), 2: float(sys.argv[5]), 5: float(sys.argv[6])}
sys.path.insert(0, str(src))
import event_scorer as E  # noqa: E402
import threshold_calibration as C  # noqa: E402

col = f"generic_fold{fold}"
t0 = time.time()
runs, hours, n = [], 0.0, 0
for f in sorted(glob.glob(str(scores_dir / "sub-*.parquet"))):
    d = pd.read_parquet(f)
    if col not in d.columns:
        continue
    d = d[d.label == 0].sort_values(["run", "start_s"])
    n += len(d)
    for _, r in d.groupby("run"):
        st = r.start_s.to_numpy(float)
        brk = np.flatnonzero(np.diff(st) > 2.0)
        hours += float(((np.r_[st[brk], st[-1]] + 2.0) - np.r_[st[0], st[brk + 1]]).sum()) / 3600.0
        runs.append(E.smooth_run(E.RunWindows(st, r[col].to_numpy(float))))
print(f"fold {fold}: {n:,} background windows, {hours:.9f} h ({time.time() - t0:.0f}s)", flush=True)
starts, scores, offsets = C._flatten(runs)
for r, cut in claimed.items():
    cap = int(np.floor(r * hours / 24 + 1e-12))
    count = C._count_exact_fast(starts, scores, offsets, cut, 10**9)
    below = np.nextafter(cut, -np.inf)
    count_below = C._count_exact_fast(starts, scores, offsets, below, 10**9)
    lo = max(0.0, cut - 0.15)
    grid = np.linspace(lo, below, 3000)
    worst = min(C._count_exact_fast(starts, scores, offsets, g, cap) for g in grid)  # early stop at cap+1
    print(f"target {r}: cap {cap} | alarms at cut-off {count} (<= cap: {count <= cap}) | "
          f"alarms just below cut-off {count_below} (> cap: {count_below > cap}) | "
          f"min alarms over 3,000 cut-offs in [{lo:.3f}, cut-off): {worst} (> cap: {worst > cap})", flush=True)
