"""Summarize amendment v1.3 R1 (matched-background k-curve). Estimates only, patient bootstrap 10,000, seed 0."""
import json, sys
import numpy as np, pandas as pd

def ci(x, reps=10_000, seed=0):
    r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (reps, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

d = pd.read_csv(sys.argv[1]); ref = pd.read_csv(sys.argv[2]).set_index("patient_id")
chk = d.set_index("patient_id")
check = {c: float((chk[f"auroc_{c}"] - ref.loc[chk.index, f"auroc_{c}"]).abs().max())
         for c in ["generic", "background_only"]}
check["personalized_k1"] = float((chk.auroc_personalized_k1 - ref.loc[chk.index, "auroc_personalized"]).abs().max())
out = {"n_patients": len(d), "k1_reproduces_v1.1_same_k1_max_abs_diff": check,
       "background_only_vs_generic": None, "by_k": {}}
bo = (d.auroc_background_only - d.auroc_generic).to_numpy()
out["background_only_vs_generic"] = dict(mean=bo.mean(), ci=ci(bo), improved=int((bo > 0).sum()))
for k in (1, 3, 5):
    g = (d[f"auroc_personalized_k{k}"] - d.auroc_generic).to_numpy()
    o = (d[f"auroc_personalized_k{k}"] - d.auroc_background_only).to_numpy()
    out["by_k"][k] = dict(gain_vs_generic=g.mean(), gain_ci=ci(g), median=float(np.median(g)), improved=int((g > 0).sum()),
                          own_seizure_vs_bg=o.mean(), own_ci=ci(o), own_positive=int((o > 0).sum()))
for k in (3, 5):
    dk = (d[f"auroc_personalized_k{k}"] - d.auroc_personalized_k1).to_numpy()
    out["by_k"][k][f"k{k}_minus_k1"] = dict(mean=dk.mean(), ci=ci(dk), positive=int((dk > 0).sum()))
print(json.dumps(out, indent=2, default=float))
