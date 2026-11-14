"""Independent recomputation of Edward's 645 P_k candidate cut-offs (A7), using the shared
pk_scores_primary_k3_g6.parquet, interval-union calibration hours (prereg.md §13, 2026-11-13) and
PR #11's exact ascending search (calibrate_thresholds). Reads no test-period data."""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(sys.argv[1])          # PR #11 src/ checkout
pk_path = Path(sys.argv[2])      # pk_scores_primary_k3_g6.parquet
edward = Path(sys.argv[3])       # Edward's CSV
out = Path(sys.argv[4])
sys.path.insert(0, str(src))
import event_scorer as E  # noqa: E402
import threshold_calibration as C  # noqa: E402

assert hashlib.sha256(pk_path.read_bytes()).hexdigest().startswith("be52b5b885408226"), "P_k input hash mismatch"
pk = pd.read_parquet(pk_path).sort_values(["patient_id", "run", "start_s"])
ed = pd.read_csv(edward)
cols = ["generic", "personalized", "background_only", "other_patient_s0", "other_patient_s1"]
rows, t0 = [], time.time()
for pid, g in pk.groupby("patient_id", sort=True):
    hours = 0.0
    for _, r in g.groupby("run"):
        st = r.start_s.to_numpy(dtype=float)
        brk = np.flatnonzero(np.diff(st) > 2.0)          # union of [s, s+2): new block when gap > 2 s
        starts = np.r_[st[0], st[brk + 1]]
        ends = np.r_[st[brk], st[-1]] + 2.0
        hours += float((ends - starts).sum()) / 3600.0
    for c in cols:
        runs = {str(run): E.RunWindows(r.start_s.to_numpy(float), r[c].to_numpy(float)) for run, r in g.groupby("run")}
        for res in C.calibrate_thresholds(runs, calibration_hours=hours, cutoff_source=f"verify:{pid}:{c}", engine="numba"):
            rows.append(dict(patient_id=pid, score_column=c, target_fa_per_24h=res.target_fa_per_24h,
                             my_cutoff=res.cutoff, my_alarms=res.calibration_alarm_count, my_hours=hours))
    print(f"{pid} done ({time.time() - t0:.0f}s)", flush=True)
mine = pd.DataFrame(rows)
m = mine.merge(ed, on=["patient_id", "score_column", "target_fa_per_24h"], how="outer", indicator=True)
m["cutoff_match"] = np.isclose(m.my_cutoff, m.cutoff, rtol=0, atol=1e-12)
m["alarms_match"] = m.my_alarms == m.calibration_alarms
m["hours_diff"] = (m.my_hours - m.calibration_hours).abs()
m.to_csv(out, index=False)
print(f"\nrows: mine {len(mine)}, Edward {len(ed)}, unmatched {int((m._merge != 'both').sum())}")
print(f"cut-offs identical: {int(m.cutoff_match.sum())}/{len(m)} | alarm counts identical: {int(m.alarms_match.sum())}/{len(m)}"
      f" | max calibration-hours difference: {m.hours_diff.max():.2e} h")
bad = m[~(m.cutoff_match & m.alarms_match)]
print(bad[["patient_id", "score_column", "target_fa_per_24h", "cutoff", "my_cutoff", "calibration_alarms", "my_alarms"]].head(20).to_string(index=False) if len(bad) else "no mismatches")
