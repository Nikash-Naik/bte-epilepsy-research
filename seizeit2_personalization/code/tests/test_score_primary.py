"""Tests for score_primary.py. Needs scipy and scikit-learn (reference implementations) and
data_summary/recordings_exact.csv (not committed).
Run from seizeit2_personalization/: python code/tests/test_score_primary.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import score_primary as S  # noqa: E402

rng = np.random.default_rng(1)

# 1. metrics equal scikit-learn, including heavy ties and rare positives
for trial in range(300):
    n = int(rng.integers(5, 400))
    y = (rng.random(n) < rng.uniform(0.002, 0.5)).astype(int)
    if y.sum() == 0 or y.sum() == n:
        continue
    s = rng.normal(size=n) + y * rng.uniform(0, 2)
    if trial % 3 == 0:
        s = np.round(s, 1)  # ties
    if trial % 7 == 0:
        s = np.round(s)  # heavy ties
    assert abs(S.auroc(y, s) - roc_auc_score(y, s)) < 1e-12, trial
    assert abs(S.auprc(y, s) - average_precision_score(y, s)) < 1e-12, trial

# 2. paired t-test equals scipy ttest_rel on the two metric vectors
a, b = rng.normal(0.80, 0.05, 43), rng.normal(0.80, 0.05, 43)
t = S.paired_t(b - a)
ref = stats.ttest_rel(b, a)
assert abs(t["t"] - ref.statistic) < 1e-10 and abs(t["p_two_sided"] - ref.pvalue) < 1e-10 and t["df"] == 42

# 3. bootstrap: deterministic, patient-level, covers the mean
g = rng.normal(0.01, 0.08, 43)
ci1, ci2 = S.bootstrap_ci(g), S.bootstrap_ci(g)
assert ci1 == ci2 and ci1[0] < g.mean() < ci1[1]

# 4. leave-one-out flags a single driving patient
gs = pd.Series(np.r_[np.full(20, -0.001), 0.5], index=[f"sub-{i:03d}" for i in range(21)])
loo = S.loo_influence(gs)
assert loo["most_influential_patient"] == "sub-020" and loo["sign_flips_without_one_patient"]

# 5. end to end on synthetic Group B windows inside the frozen k=1, 6 h test periods
splits = ROOT / "splits_exact"
rec = pd.read_csv(ROOT / "data_summary/recordings_exact.csv").sort_values(["patient_id", "run"])
rec["run_start_s"] = rec.groupby("patient_id").duration_s.cumsum() - rec.duration_s
per1 = S.eligible_periods(splits, 1, 6)
group_b = sorted(set(per1.index) - S.primary_ids(splits))
assert len(group_b) == 29, len(group_b)


def synth(pids, per):
    rows = []
    for pid in pids:
        t0, t1 = per.loc[pid, "test_start_h"] * 3600, per.loc[pid, "test_end_h"] * 3600
        r = rec[(rec.patient_id == pid) & (rec.run_start_s + rec.duration_s > t0)]
        for x in r.itertuples():
            lo = max(0.0, t0 - x.run_start_s)
            hi = min(x.duration_s, t1 - x.run_start_s) - S.WIN_S
            if hi <= lo:
                continue
            for st in np.unique(np.round(rng.uniform(lo, hi, 60))):
                if st < lo:
                    continue
                y = int(rng.random() < 0.05)
                gen = rng.normal() + y
                rows.append((pid, x.run, float(st), y, gen, gen + rng.normal(0, 0.3) + 0.3 * y, gen + rng.normal(0, 0.3)))
        # guarantee both classes
    df = pd.DataFrame(rows, columns=["patient_id", "run", "start_s", "label", "generic", "k1", "background_only"])
    for pid in pids:
        idx = df.index[df.patient_id == pid]
        df.loc[idx[0], "label"], df.loc[idx[1], "label"] = 1, 0
    return df


df = synth(group_b, per1)
tmp = Path(tempfile.mkdtemp())
df.to_csv(tmp / "pilot.csv.gz", index=False)
base = [sys.executable, str(ROOT / "code/score_primary.py"), "--reference", "generic",
        "--variants", "k1", "background_only", "--confirmatory", "k1", "--k", "1", "--gap", "6",
        "--recordings", str(ROOT / "data_summary/recordings_exact.csv"), "--splits", str(splits)]
r = subprocess.run(base + ["--scores", str(tmp / "pilot.csv.gz"), "--out", str(tmp / "pilot.json")],
                   capture_output=True, text=True, cwd=ROOT)
assert r.returncode == 0, r.stderr + r.stdout
out = json.loads((tmp / "pilot.json").read_text())
assert out["n_patients"] == 29 and out["test_window_check"]["status"] == "PASS"
assert out["primary_patients_scored"] == []
pp = pd.read_csv(tmp / "pilot_per_patient.csv").set_index("patient_id")
for pid in group_b[:5]:  # per-patient values recomputed independently
    g = df[df.patient_id == pid]
    assert abs(pp.loc[pid, "auroc_gain_k1"] - (roc_auc_score(g.label, g.k1) - roc_auc_score(g.label, g.generic))) < 1e-12
assert abs(out["variants"]["k1"]["auroc"]["mean_gain"] - pp["auroc_gain_k1"].mean()) < 1e-12
assert abs(out["confirmatory"]["p_two_sided"] - stats.ttest_1samp(pp["auroc_gain_k1"], 0).pvalue) < 1e-12

# 6. a window before the test start is rejected
early = df.iloc[[0]].copy()
pid = early.patient_id.iloc[0]
early["run"] = int(per1.loc[pid, "pers_last_run"])
early["start_s"] = 0.0
pd.concat([df, early]).to_csv(tmp / "early.csv.gz", index=False)
r = subprocess.run(base + ["--scores", str(tmp / "early.csv.gz"), "--out", str(tmp / "e.json")],
                   capture_output=True, text=True, cwd=ROOT)
assert r.returncode != 0 and "windows_before_test_start" in r.stdout, r.stdout + r.stderr

# 7. a missing score (non-identical windows) is rejected
d2 = df.copy()
d2.loc[d2.index[3], "k1"] = np.nan
d2.to_csv(tmp / "nan.csv.gz", index=False)
r = subprocess.run(base + ["--scores", str(tmp / "nan.csv.gz"), "--out", str(tmp / "n.json")],
                   capture_output=True, text=True, cwd=ROOT)
assert r.returncode != 0 and "not identical" in r.stderr

# 8. primary-43 patients are refused without --allow-primary and an existing tag
per3 = S.eligible_periods(splits, 3, 6)
prim = sorted(S.primary_ids(splits))[:3]
dp = synth(prim, per3).rename(columns={"k1": "k3"})
dp.to_csv(tmp / "prim.csv.gz", index=False)
p3 = [x if x != "k1" else "k3" for x in base]
p3[p3.index("--k") + 1] = "3"
r = subprocess.run(p3 + ["--scores", str(tmp / "prim.csv.gz"), "--out", str(tmp / "p.json")],
                   capture_output=True, text=True, cwd=ROOT)
assert r.returncode != 0 and "refusing" in r.stderr
r = subprocess.run(p3 + ["--scores", str(tmp / "prim.csv.gz"), "--out", str(tmp / "p.json"),
                         "--allow-primary", "--prereg-tag", "no-such-tag"], capture_output=True, text=True, cwd=ROOT)
assert r.returncode != 0 and "not found" in r.stderr
assert not (tmp / "p.json").exists()

# 9. donor averaging: per-patient metric is the mean over the two donor columns
dd = df.assign(op_s0=df.generic + rng.normal(0, 0.5, len(df)), op_s1=df.generic + rng.normal(0, 0.5, len(df)))
dd.to_csv(tmp / "donors.csv.gz", index=False)
r = subprocess.run(base + ["--scores", str(tmp / "donors.csv.gz"), "--out", str(tmp / "d.json"),
                           "--average", "other_patient=op_s0,op_s1"], capture_output=True, text=True, cwd=ROOT)
assert r.returncode == 0, r.stderr
pp = pd.read_csv(tmp / "d_per_patient.csv").set_index("patient_id")
pid = group_b[0]
g = dd[dd.patient_id == pid]
want = (roc_auc_score(g.label, g.op_s0) + roc_auc_score(g.label, g.op_s1)) / 2 - roc_auc_score(g.label, g.generic)
assert abs(pp.loc[pid, "auroc_gain_other_patient"] - want) < 1e-12
assert "other_patient" in json.loads((tmp / "d.json").read_text())["variants"]

print("SCORING TESTS PASSED")
