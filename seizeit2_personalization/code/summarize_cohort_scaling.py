"""Summarize the cohort-size scaling run (exploratory amendment v1.2-CS). Estimates only, no p-values.

For each size n: per-patient AUROC gain (personalized - generic, personalized - background_only,
background_only - generic) averaged over draws, then the mean over patients with a patient bootstrap
95% CI (10,000 resamples, seed 0; resample patients, keep each patient's draw-averaged gain).
Also reports mean generic AUROC per n, and the draw-to-draw SD of the cohort mean gain.

n = 100 comes from the v1.1 primary per-patient file (--primary-csv) unless cs_n100 files exist.

  python summarize_cohort_scaling.py --in-dir ../results_v1.2_cohort_scaling \
      --primary-csv ../results_v1.1/primary_per_patient.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTRASTS = {"gain_vs_generic": ("personalized", "generic"),
             "gain_vs_background_only": ("personalized", "background_only"),
             "background_only_vs_generic": ("background_only", "generic")}


def boot_ci(x: np.ndarray, reps: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(reps, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--primary-csv", type=Path, help="v1.1 per-patient AUROCs, used as n=100")
    ap.add_argument("--primary-n", type=int, default=100)
    a = ap.parse_args()

    df = pd.concat([pd.read_csv(f) for f in sorted(a.in_dir.glob("cs_n*_d*.csv"))], ignore_index=True)
    if a.primary_csv and a.primary_n not in set(df.n):
        pr = pd.read_csv(a.primary_csv).rename(columns={"auroc_generic": "generic",
                                                         "auroc_personalized": "personalized",
                                                         "auroc_background_only": "background_only"})
        need = {"patient_id", "generic", "personalized", "background_only"}
        if not need <= set(pr.columns):
            raise SystemExit(f"{a.primary_csv} needs per-patient AUROC columns {sorted(need)}; "
                             f"found {list(pr.columns)}. Rename them or re-run with --sizes 100.")
        df = pd.concat([df, pr[list(need)].assign(n=a.primary_n, draw=0)], ignore_index=True)

    for name, (x, y) in CONTRASTS.items():
        df[name] = df[x] - df[y]
    out = []
    for n, g in df.groupby("n"):
        per_pt = g.groupby("patient_id")[[*CONTRASTS, "generic", "personalized"]].mean()
        per_draw = g.groupby("draw")[list(CONTRASTS)].mean()
        row = dict(n=int(n), n_draws=int(g.draw.nunique()), n_patients=len(per_pt),
                   generic_auroc=per_pt.generic.mean(), personalized_auroc=per_pt.personalized.mean())
        for c in CONTRASTS:
            lo, hi = boot_ci(per_pt[c].to_numpy())
            row.update({c: per_pt[c].mean(), f"{c}_lo": lo, f"{c}_hi": hi,
                        f"{c}_improved": int((per_pt[c] > 0).sum()),
                        f"{c}_draw_sd": float(per_draw[c].std(ddof=1)) if len(per_draw) > 1 else np.nan})
        out.append(row)
    res = pd.DataFrame(out).sort_values("n")
    path = a.in_dir / "cs_summary.csv"
    res.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    cols = ["n", "n_draws", "generic_auroc", "gain_vs_generic", "gain_vs_generic_lo", "gain_vs_generic_hi",
            "gain_vs_background_only", "gain_vs_background_only_lo", "gain_vs_background_only_hi"]
    print(res[cols].round(4).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
