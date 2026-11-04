"""Tests for select_w.py on synthetic rehearsal tables over the real frozen splits.
Run from seizeit2_personalization/: python code/tests/test_select_w.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import select_w as S  # noqa: E402

splits = ROOT / "splits_exact"
elig = S.rehearsal_patients(splits)
assert len(elig) == 43
rng = np.random.default_rng(0)


def table(best_w_by_fold=None):
    rows = []
    for f in range(5):
        for r in elig.itertuples():
            if r.fold == f:
                continue
            g = rng.uniform(0.6, 0.95)
            for w in S.W_GRID:
                bump = 0.02 if best_w_by_fold and w == best_w_by_fold[f] else 0.0
                rows.append((f, r.patient_id, r.fold, w, f"{f};{r.fold}", g, g + bump + rng.normal(0, 1e-4)))
    return pd.DataFrame(rows, columns=["outer_fold", "patient_id", "patient_fold", "w",
                                       "generic_excluded_folds", "auroc_generic", "auroc_personalized"])


def fails(df, msg):
    try:
        S.validate(df, splits)
    except AssertionError as e:
        assert msg in str(e), (msg, str(e))
        return
    raise AssertionError(f"expected failure: {msg}")


# 1. clean table passes; argmax recovered per fold
target = {0: 1, 1: 5, 2: 10, 3: 20, 4: 1}
t = table(target)
S.validate(t, splits)
sel = S.choose(t)
assert {f: v["w"] for f, v in sel.items()} == target
assert all(v["n_rehearsal_patients"] == (elig.fold != f).sum() for f, v in sel.items())

# 2. ties go to the smaller w
t2 = table()
t2["auroc_personalized"] = t2["auroc_generic"] + 0.01
assert {v["w"] for v in S.choose(t2).values()} == {1}

# 3. leaks and malformed inputs are rejected
bad = t.copy(); i = bad.index[0]
bad.loc[i, "outer_fold"] = bad.loc[i, "patient_fold"]
fails(bad, "outer-fold patient")
bad = t.copy(); bad.loc[bad.index[0], "generic_excluded_folds"] = str(bad.loc[bad.index[0], "outer_fold"])
fails(bad, "must exclude exactly")
bad = t[t.patient_id != elig.patient_id.iloc[0]]
fails(bad, "incomplete")
bad = t[~((t.patient_id == elig.patient_id.iloc[0]) & (t.w == 20))]
try:
    S.validate(bad, splits)
    raise AssertionError("missing w not caught")
except AssertionError as e:
    assert "all of" in str(e) or "incomplete" in str(e), str(e)
bad = t.copy(); bad.loc[bad.index[0], "patient_id"] = "sub-005"  # Group B, not k=3 eligible
fails(bad, "not eligible")
bad = t.copy(); bad.loc[bad.index[0], "auroc_generic"] += 0.1
fails(bad, "varies across w")

# 4. CLI output is sealed (no gains) unless --unseal
tmp = Path(tempfile.mkdtemp())
t.to_csv(tmp / "r.csv", index=False)
cmd = [sys.executable, str(ROOT / "code/select_w.py"), "--rehearsal", str(tmp / "r.csv"), "--splits", str(splits)]
r = subprocess.run(cmd + ["--out", str(tmp / "s.json")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
out = json.loads((tmp / "s.json").read_text())
assert out["sealed"] and "mean_gain_by_fold_and_w" not in out and "gain" not in r.stdout
assert {int(k): v for k, v in out["w_by_fold"].items()} == target
r = subprocess.run(cmd + ["--out", str(tmp / "u.json"), "--unseal"], capture_output=True, text=True)
assert "mean_gain_by_fold_and_w" in json.loads((tmp / "u.json").read_text())

print("W SELECTION TESTS PASSED")
