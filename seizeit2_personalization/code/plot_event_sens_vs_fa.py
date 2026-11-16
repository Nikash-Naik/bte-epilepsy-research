"""Event sensitivity vs realized false alarms per 24 h (A7, feature model, k=3, 6 h gap).

Input (either):
  * event_ci.json from code/event_ci.py run on the official events.csv (SHA-256 ee80a036...).
    The other-patient control is the mean of the two donor seeds, as for AUROC. This is the
    version used for the paper.
  * the exploratory patient-bootstrap CSV from A7_Event_CI_Exploratory_Results.zip (both seeds
    shown separately; CIs not from event_ci.py).
Writes event_sens_vs_fa.{png,pdf} and event_sens_vs_fa_table.{csv,md} to <out_dir>.
Descriptive: points sit at the realized test false-alarm rate, not at the calibration target.

Usage (from seizeit2_personalization/):
    python code/plot_event_sens_vs_fa.py results_a7_v1.1/event_ci.json results_a7_v1.1
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

# Fixed categorical order (validated palette, light mode); marker shape is the secondary encoding.
VARIANTS = [
    # key, label, colour, marker, linestyle
    ("generic", "Generic", "#2a78d6", "o", "-"),
    ("personalized", "Personalized", "#eb6834", "s", "-"),
    ("threshold_only", "Threshold-only (control)", "#1baf7a", "D", "--"),
    ("background_only", "Background-only (control)", "#eda100", "^", "--"),
    ("other_patient_s0", "Other-patient, seed 0 (control)", "#e87ba4", "v", "--"),
    ("other_patient_s1", "Other-patient, seed 1 (control)", "#008300", "P", "--"),
]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

if SRC.suffix == ".json":  # official event_ci.py output (other-patient seeds averaged)
    import json
    ec = json.loads(SRC.read_text())
    recs = []
    for metric, by_t in ec["metrics"].items():
        for t, r in by_t.items():
            for v, lv in r["levels"].items():
                recs.append({"variant": v, "target_fa_per_24h": int(t),
                             f"{metric}_mean_patient_level": lv["mean"],
                             f"{metric}_ci95_mean_lower": lv["bootstrap_ci95_mean"][0],
                             f"{metric}_ci95_mean_upper": lv["bootstrap_ci95_mean"][1]})
    wide = pd.DataFrame(recs).groupby(["variant", "target_fa_per_24h"], as_index=False).first()
    VARIANTS = [x for x in VARIANTS if not x[0].startswith("other_patient_s")]
    VARIANTS.append(("other_patient", "Other-patient, mean of 2 seeds (control)", "#e87ba4", "v", "--"))
    CI_NOTE = "event_ci.py, official events.csv ee80a036"
else:  # exploratory CSV from the zip
    df = pd.read_csv(SRC)
    wide = df.pivot_table(
        index=["variant", "target_fa_per_24h"],
        columns="metric",
        values=["mean_patient_level", "ci95_mean_lower", "ci95_mean_upper"],
    )
    wide.columns = [f"{m}_{s}" for s, m in wide.columns]
    wide = wide.reset_index()
    CI_NOTE = "exploratory, unadjusted"

# ---- table: sensitivity at each calibration target, with realized FA/24 h ----
rows = []
for key, label, *_ in VARIANTS:
    for _, r in wide[wide.variant == key].sort_values("target_fa_per_24h").iterrows():
        rows.append({
            "variant": label,
            "target_fa_per_24h": int(r.target_fa_per_24h),
            "sensitivity_pct": 100 * r.sensitivity_mean_patient_level,
            "sens_ci_lo": 100 * r.sensitivity_ci95_mean_lower,
            "sens_ci_hi": 100 * r.sensitivity_ci95_mean_upper,
            "realized_fa_per_24h": r.fa_per_24h_mean_patient_level,
            "fa_ci_lo": r.fa_per_24h_ci95_mean_lower,
            "fa_ci_hi": r.fa_per_24h_ci95_mean_upper,
        })
tab = pd.DataFrame(rows)
tab.round(3).to_csv(OUT / "event_sens_vs_fa_table.csv", index=False)
with open(OUT / "event_sens_vs_fa_table.md", "w") as f:
    f.write("| Variant | Target FA/24 h | Event sensitivity, % (95% CI) | Realized FA/24 h (95% CI) |\n|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['variant']} | {r['target_fa_per_24h']} | {r['sensitivity_pct']:.1f} ({r['sens_ci_lo']:.1f} to {r['sens_ci_hi']:.1f}) "
                f"| {r['realized_fa_per_24h']:.1f} ({r['fa_ci_lo']:.1f} to {r['fa_ci_hi']:.1f}) |\n")

# ---- figure ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

for t in (1, 2, 5):  # nominal calibration targets
    ax.axvline(t, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(t, 101, f"target\n{t}/24 h", ha="center", va="bottom", fontsize=7, color=MUTED)

for key, label, col, mk, ls in VARIANTS:
    d = wide[wide.variant == key].sort_values("target_fa_per_24h")
    x, y = d.fa_per_24h_mean_patient_level, 100 * d.sensitivity_mean_patient_level
    ax.errorbar(x, y,
                xerr=[x - d.fa_per_24h_ci95_mean_lower, d.fa_per_24h_ci95_mean_upper - x],
                yerr=[y - 100 * d.sensitivity_ci95_mean_lower, 100 * d.sensitivity_ci95_mean_upper - y],
                fmt="none", ecolor=col, elinewidth=0.9, alpha=0.45, capsize=0, zorder=2)
    ax.plot(x, y, ls=ls, lw=2, color=col, marker=mk, ms=7, mec=SURFACE, mew=1.5,
            label=label, zorder=3)
    if key in ("generic", "personalized"):  # selective direct labels: target of each point
        for xi, yi, t in zip(x, y, d.target_fa_per_24h):
            dy = -11 if key == "generic" else 8
            ax.annotate(f"{int(t)}", (xi, yi), textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=7, color=INK2)

ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20, 40])
ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
ax.set_xlim(0.6, 40)
ax.set_ylim(0, 100)
ax.set_xlabel("Realized false alarms per 24 h of test recording (log scale)")
ax.set_ylabel("Event sensitivity, % (any-overlap)")
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK)

fig.suptitle("Event sensitivity vs realized false-alarm rate (feature model, k = 3, 6 h gap, n = 43)",
             x=0.02, ha="left", fontsize=10, color=INK, y=0.985)
fig.text(0.02, 0.925,
         "Each line: cut-offs calibrated on training data for 1, 2 and 5 false alarms/24 h (point labels = target). "
         "Points sit at the\nrealized test rate. Mean across patients; bars = 95% patient-bootstrap CIs "
         f"(10,000 resamples, seed 0; {CI_NOTE}).",
         fontsize=7, color=INK2, ha="left", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"event_sens_vs_fa.{ext}", dpi=300, facecolor=SURFACE)
print("wrote", *sorted(p.name for p in OUT.iterdir()))
