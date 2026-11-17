"""POST HOC trend test for exploratory amendment v1.2-CS (prereg.md §13, 2026-11-16; overrides CS3).

Per patient: OLS slope of the draw-averaged AUROC gain (personalized - generic) on log2(n), n = 10, 25, 50, 100
(n = 100 from the v1.1 primary per-patient file). Main: two-sided one-sample t-test of the 43 slopes against 0.
Robustness: sign-flip permutation test of the mean slope (100,000 random flips, seed 0, two-sided).

  python cs_posthoc_trend_test.py --in-dir ../results_v1.2_cohort_scaling --primary-csv ../results_v1.1/primary_per_patient.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--in-dir", type=Path, required=True)
ap.add_argument("--primary-csv", type=Path, required=True)
a = ap.parse_args()

df = pd.concat([pd.read_csv(f) for f in sorted(a.in_dir.glob("cs_n*_d*.csv"))], ignore_index=True)
df["gain"] = df.personalized - df.generic
g = df.groupby(["patient_id", "n"]).gain.mean().unstack("n")
pr = pd.read_csv(a.primary_csv).set_index("patient_id")
g[100] = pr.auroc_personalized - pr.auroc_generic
g = g[sorted(g.columns)]
assert len(g) == 43 and not g.isna().any().any(), "need all 43 patients at every size"
x = np.log2(np.array(g.columns, float))
xc = x - x.mean()
slopes = (g.to_numpy() - g.to_numpy().mean(1, keepdims=True)) @ xc / (xc @ xc)  # gain change per doubling of n

t = stats.ttest_1samp(slopes, 0.0)
lo, hi = t.confidence_interval(0.95)
rng = np.random.default_rng(0)
signs = rng.choice([-1.0, 1.0], size=(100_000, len(slopes)))
null = (signs * slopes).mean(1)
p_perm = (1 + np.sum(np.abs(null) >= abs(slopes.mean()))) / (1 + len(null))

res = dict(
    label="POST HOC (prereg.md §13 2026-11-16); exploratory; overrides v1.2-CS CS3",
    sizes=[int(c) for c in g.columns], n_patients=len(slopes),
    mean_gain_by_n={int(c): float(g[c].mean()) for c in g.columns},
    slope_unit="AUROC gain change per doubling of generic cohort size",
    mean_slope=float(slopes.mean()), slope_ci95=[float(lo), float(hi)], median_slope=float(np.median(slopes)),
    patients_negative_slope=int((slopes < 0).sum()),
    t_test=dict(t=float(t.statistic), df=int(t.df), p_two_sided=float(t.pvalue)),
    sign_flip_permutation=dict(flips=100_000, seed=0, p_two_sided=float(p_perm)),
)
out = a.in_dir / "cs_posthoc_trend_test.json"
out.write_text(json.dumps(res, indent=2) + "\n")
pd.DataFrame({"patient_id": g.index, "slope_per_doubling": slopes}).to_csv(a.in_dir / "cs_posthoc_slopes.csv", index=False)
print(json.dumps(res, indent=2))
