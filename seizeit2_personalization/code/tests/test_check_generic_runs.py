"""Tests for check_generic_runs.py on synthetic manifests built over the real split layout.
Run from seizeit2_personalization/: python code/tests/test_check_generic_runs.py
Needs data_summary/recordings_exact.csv (not committed) and splits_exact/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import check_generic_runs as G  # noqa: E402

folds = pd.read_csv(ROOT / "splits_exact/folds.csv")
periods = pd.read_csv(ROOT / "splits_exact/periods_k.csv")
rec = pd.read_csv(ROOT / "data_summary/recordings_exact.csv")
rt = G.run_table(rec)
cut = G.earliest_test_start_s(periods)
rng = np.random.default_rng(0)


def windows(strict: bool, per_run: int = 3) -> pd.DataFrame:
    """A few windows per run of every patient; strict = only windows ending before the test start."""
    rows = []
    for r in rt.itertuples():
        for s in rng.uniform(0, r.duration_s - G.WIN_S, per_run).round():
            end_abs = r.run_start_s + s + G.WIN_S
            if strict and r.patient_id in cut.index and end_abs > cut[r.patient_id]:
                continue
            rows.append((r.patient_id, r.run, float(s), 0))
    return pd.DataFrame(rows, columns=["patient_id", "run", "start_s", "label"])


def manifest(w: pd.DataFrame) -> pd.DataFrame:
    fold_of = dict(zip(folds.patient_id, folds.fold))
    parts = [w[w.patient_id.map(fold_of) != f].assign(fold=f) for f in range(5)]
    return pd.concat(parts, ignore_index=True)


strict_ok = manifest(windows(strict=True))
loose = manifest(windows(strict=False))

r = G.check(strict_ok, folds, periods, rec, "strict")
assert r["overall"] == "PASS", r
assert r["checks"]["G2 coverage"]["status"] == "PASS"

r = G.check(loose, folds, periods, rec, "strict")
assert r["checks"]["G4 test-period rule"]["status"] == "FAIL"
assert r["checks"]["G4 test-period rule"]["n_test_period_windows"] > 0

r = G.check(loose, folds, periods, rec, "per-patient")
assert r["overall"] == "PASS" and r["checks"]["G4 test-period rule"]["n_test_period_windows"] > 0

# a held-out-fold patient leaks into its own fold's generic model
leak = strict_ok.iloc[[0]].copy()
leak["fold"] = int(folds.set_index("patient_id").fold[leak.patient_id.iloc[0]])
r = G.check(pd.concat([strict_ok, leak]), folds, periods, rec, "strict")
assert r["checks"]["G1 fold isolation"]["status"] == "FAIL"

# a window straddling the exact test boundary (mid-run) must fail in strict mode
pid = cut.index[0]
t = cut[pid]
row = rt[(rt.patient_id == pid) & (rt.run_start_s <= t) & (rt.run_start_s + rt.duration_s > t)].iloc[0]
s = t - row.run_start_s - 1.0  # window [t-1, t+1)
f = (int(folds.set_index("patient_id").fold[pid]) + 1) % 5
straddle = pd.DataFrame([(f, pid, row.run, s, 0)], columns=["fold", "patient_id", "run", "start_s", "label"])
r = G.check(pd.concat([strict_ok, straddle]), folds, periods, rec, "strict")
assert r["checks"]["G4 test-period rule"]["n_test_period_windows"] == 1

# window past the end of its run
bad = strict_ok.iloc[[0]].copy()
bad["start_s"] = 1e9
r = G.check(pd.concat([strict_ok, bad]), folds, periods, rec, "strict")
assert r["checks"]["G3 run bounds"]["status"] == "FAIL"

# a missing training patient is a warning, not a failure
r = G.check(strict_ok[strict_ok.patient_id != "sub-002"], folds, periods, rec, "strict")
assert r["checks"]["G2 coverage"]["status"] == "WARN" and r["overall"] == "PASS"

# IDs without the sub- prefix (Nikash's convention) are accepted
alt = strict_ok.assign(patient_id=strict_ok.patient_id.str[4:])
assert G.check(alt, folds, periods, rec, "strict")["overall"] == "PASS"

print("GENERIC-RUN LEAK CHECK TESTS PASSED")
