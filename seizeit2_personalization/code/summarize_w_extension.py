"""Amendment v1.5 L1 summary: gain at each fold's rehearsal-selected w, and the fixed-w curve (estimates only)."""
import json
import numpy as np, pandas as pd

def ci(x, reps=10_000, seed=0):
    r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (reps, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def est(x):
    x = np.asarray(x); return {"mean": float(x.mean()), "ci95": ci(x), "median": float(np.median(x)), "n_positive": int((x > 0).sum())}

e = pd.read_csv("results_v1.5/w_ext_per_patient.csv").set_index("patient_id")
v = pd.read_csv("results_v1.1/primary_per_patient.csv").set_index("patient_id").loc[e.index]
sel = {int(f): s["w"] for f, s in json.load(open("results_v1.5/w_selection_v15.json"))["folds"].items()}
def col(w, kind):
    return v[f"auroc_{kind}"] if w == 1 else e[f"auroc_{kind}_w{w:g}"]
out = {"selected_w_by_fold": sel, "fixed_w": {}}
for w in (0.25, 0.5, 1):
    P, B, G = col(w, "personalized"), col(w, "background_only"), e.auroc_generic
    out["fixed_w"][str(w)] = {"gain_vs_generic": est(P - G), "background_only_vs_generic": est(B - G),
                              "personalized_vs_background_only": est(P - B),
                              "sub051": {"gain": float((P - G)["sub-051"]), "background_only": float((B - G)["sub-051"])}}
P = pd.Series([col(sel[f], "personalized")[p] for p, f in e.fold.items()], index=e.index)
B = pd.Series([col(sel[f], "background_only")[p] for p, f in e.fold.items()], index=e.index)
out["selected_w"] = {"gain_vs_generic": est(P - e.auroc_generic), "background_only_vs_generic": est(B - e.auroc_generic),
                     "personalized_vs_background_only": est(P - B), "sub051_gain": float((P - e.auroc_generic)["sub-051"])}
json.dump(out, open("results_v1.5/w_extension_summary.json", "w"), indent=2)
s = out["selected_w"]
print("selected w:", sel)
for k in ("gain_vs_generic", "background_only_vs_generic", "personalized_vs_background_only"):
    print(f"  {k:32s} {s[k]['mean']:+.4f} ({s[k]['ci95'][0]:+.4f} to {s[k]['ci95'][1]:+.4f}) n+={s[k]['n_positive']}")
print("  sub-051 gain", round(s["sub051_gain"], 3))
