"""Summarize amendment v1.4 (official split) next to v1.1 for the same patients. Estimates only."""
import json, sys
import numpy as np, pandas as pd

def ci(x, reps=10_000, seed=0):
    r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (reps, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

o = pd.read_csv(sys.argv[1]).set_index("patient_id")
v = pd.read_csv(sys.argv[2]).set_index("patient_id").loc[o.index]
def summ(df):
    g = (df.auroc_personalized - df.auroc_generic).to_numpy(); b = (df.auroc_background_only - df.auroc_generic).to_numpy()
    s = (df.auroc_personalized - df.auroc_background_only).to_numpy()
    return dict(generic_mean=df.auroc_generic.mean(), personalized_mean=df.auroc_personalized.mean(),
                gain=g.mean(), gain_ci=ci(g), gain_median=float(np.median(g)), improved=int((g > 0).sum()),
                bg_only_gain=b.mean(), bg_only_ci=ci(b), own_seizure=s.mean(), own_ci=ci(s), own_positive=int((s > 0).sum()))
print(json.dumps({"patients": list(o.index), "n": len(o), "official_split": summ(o), "v1_1_five_fold_same_patients": summ(v)},
                 indent=2, default=float))
