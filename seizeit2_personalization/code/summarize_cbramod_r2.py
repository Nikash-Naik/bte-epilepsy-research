"""Independent summary of amendment v1.3 R2a/R2b CBraMod per-patient AUROCs (estimates only; 10,000 patient
bootstrap resamples, seed 0), with checks against the v1.1 CBraMod and LightGBM per-patient files."""
import json, sys
import numpy as np, pandas as pd

def ci(x, reps=10_000, seed=0):
    r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (reps, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def est(x):
    x = np.asarray(x); return {"mean": float(x.mean()), "ci95": ci(x), "median": float(np.median(x)), "n_positive": int((x > 0).sum())}

v11 = pd.read_csv("results_cbramod_v1.1/strong_k3_per_patient.csv").set_index("patient_id")
lgb = pd.read_csv("results_v1.1/primary_per_patient.csv").set_index("patient_id")
out = {}
for name in ("r2a", "r2b"):
    d = pd.read_csv(f"results_v1.3/cbramod_{name}_per_patient.csv").set_index("patient_id")
    assert len(d) == 43 and (d.index == v11.index).all()
    out[name] = {
        "windows_match_v1.1": bool((d.n_windows == lgb.loc[d.index, "n_windows"]).all() and (d.n_seizure_windows == lgb.loc[d.index, "n_seizure_windows"]).all()),
        "generic_vs_v1.1_cbramod_max_abs_diff": float((d.auroc_generic - v11.auroc_generic).abs().max()),
        "generic_auroc_median": float(d.auroc_generic.median()),
        "personalized_vs_generic": est(d.auroc_personalized - d.auroc_generic),
        "background_only_vs_generic": est(d.auroc_background_only - d.auroc_generic),
        "other_patient_vs_generic": est(d.auroc_other_patient - d.auroc_generic),
        "personalized_vs_background_only": est(d.auroc_personalized - d.auroc_background_only),
        "personalized_vs_other_patient": est(d.auroc_personalized - d.auroc_other_patient)}
json.dump(out, open("results_v1.3/cbramod_r2_summary.json", "w"), indent=2)
for n, o in out.items():
    print(n, "| windows match v1.1:", o["windows_match_v1.1"], "| generic vs v1.1 max diff %.4f" % o["generic_vs_v1.1_cbramod_max_abs_diff"])
    for k in ("personalized_vs_generic", "background_only_vs_generic", "other_patient_vs_generic", "personalized_vs_background_only", "personalized_vs_other_patient"):
        e = o[k]; print(f"   {k:34s} {e['mean']:+.4f} ({e['ci95'][0]:+.4f} to {e['ci95'][1]:+.4f}) n+={e['n_positive']}")
