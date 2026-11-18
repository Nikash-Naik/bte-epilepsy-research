"""Figure for exploratory amendment v1.2-CS: k=3 gain vs generic cohort size (log x), patient-bootstrap CIs.
Left: personalized - generic and personalized - background-only. Right: mean generic and personalized AUROC.

  python plot_cohort_scaling.py --summary ../results_v1.2_cohort_scaling/cs_summary.csv --out ../results_v1.2_cohort_scaling/cs_gain_vs_n.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--summary", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
d = pd.read_csv(a.summary).sort_values("n")
n = d.n.to_numpy()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for col, lab, c, dx in [("gain_vs_generic", "Personalized − generic", "#1f77b4", 0.97),
                        ("gain_vs_background_only", "Personalized − background-only", "#d62728", 1.03)]:
    ax1.errorbar(n * dx, d[col], yerr=[d[col] - d[f"{col}_lo"], d[f"{col}_hi"] - d[col]],
                 marker="o", capsize=3, color=c, label=lab)
ax1.axhline(0, color="grey", lw=0.8)
ax1.set(xscale="log", xlabel="Patients in generic training set (per fold)", ylabel="Mean AUROC difference (95% CI)",
        title="k = 3 gain vs generic cohort size")
ax1.set_xticks(n); ax1.set_xticklabels([str(int(v)) for v in n]); ax1.minorticks_off()
ax1.legend(frameon=False, fontsize=9)
ax2.plot(n, d.generic_auroc, "o-", color="#7f7f7f", label="Generic")
ax2.plot(n, d.personalized_auroc, "o-", color="#1f77b4", label="Personalized")
ax2.set(xscale="log", xlabel="Patients in generic training set (per fold)", ylabel="Mean AUROC (43 patients)",
        title="Starting point and end point")
ax2.set_xticks(n); ax2.set_xticklabels([str(int(v)) for v in n]); ax2.minorticks_off()
ax2.legend(frameon=False, fontsize=9)
fig.text(0.5, -0.02, "Exploratory (amendment v1.2-CS). n = 10/25/50: mean of 5 nested random draws; n = 100: v1.1 primary. "
         "Patient bootstrap, 10,000 resamples. No p-values.", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(a.out, dpi=200, bbox_inches="tight")
print(f"wrote {a.out}")
