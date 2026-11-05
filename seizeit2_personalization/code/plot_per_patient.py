"""Per-patient paired figure (proposal figure 2): generic vs personalized metric for each patient,
plus the per-patient gains with the mean and its patient-bootstrap 95% CI.

Input: the JSON and *_per_patient.csv written by score_primary.py.
    python code/plot_per_patient.py --result primary.json --variant k3 --metric auroc --out figs/per_patient_k3
Writes <out>.pdf and <out>.png. The per-patient CSV is the table view of this figure.

Colours: one hue, two shades (dataviz "before -> after per item"), validated with the dataviz
palette validator on the light surface; generic is also hollow so identity is not colour alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e1e0d9"
GENERIC = "#5598e7"       # blue 350
PERSONAL = "#184f95"      # blue 600
NAMES = {"auroc": "AUROC", "auprc": "AUPRC"}


def plot(result: dict, pp: pd.DataFrame, variant: str, metric: str, out: Path) -> None:
    ref = result["reference"]
    s = result["variants"][variant][metric]
    m = NAMES[metric]
    d = pp[[f"{metric}_{ref}", f"{metric}_{variant}", f"{metric}_gain_{variant}"]].copy()
    d.columns = ["ref", "var", "gain"]
    d = d.sort_values("gain")
    y = range(len(d))
    labels = [p.replace("sub-", "") for p in d.index]

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "font.family": "DejaVu Sans"})
    h = max(3.0, 0.16 * len(d) + 1.2)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, h), sharey=True, facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)

    # Panel A: dumbbell, generic -> personalized
    for yi, (r, v) in zip(y, zip(d["ref"], d["var"])):
        a1.plot([r, v], [yi, yi], color=TEXT_2, linewidth=1, alpha=0.5, zorder=1)
    a1.scatter(d["ref"], y, s=26, facecolor=SURFACE, edgecolor=GENERIC, linewidth=1.6, zorder=2, label="Generic")
    a1.scatter(d["var"], y, s=26, color=PERSONAL, edgecolor=SURFACE, linewidth=0.8, zorder=3,
               label="Personalized" if variant == "personalized" else f"Personalized ({variant})")
    a1.set_yticks(list(y), labels, fontsize=6.5)
    a1.set_ylabel("Patient (sorted by gain)")
    a1.set_xlabel(f"Window-level {m} on identical test windows")
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=7.5,
              labelcolor=TEXT, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)

    # Panel B: per-patient gains, zero line, mean and bootstrap CI
    a2.axvline(0, color=TEXT_2, linewidth=0.9, zorder=1)
    a2.scatter(d["gain"], y, s=22, color=PERSONAL, edgecolor=SURFACE, linewidth=0.8, zorder=3)
    lo, hi = s["bootstrap_ci95_mean"]
    a2.axvspan(lo, hi, color=GENERIC, alpha=0.18, linewidth=0, zorder=0, label="95% CI of mean")
    a2.axvline(s["mean_gain"], color=PERSONAL, linewidth=2, zorder=2, label="Mean")
    a2.axvline(s["median_gain"], color=TEXT_2, linewidth=1, linestyle=(0, (2, 2)), zorder=2, label="Median")
    a2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=7.5,
              labelcolor=TEXT, handlelength=1.6, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    a2.set_xlabel(f"{m} gain (personalized - generic)")
    a2.annotate(f"mean {s['mean_gain']:+.3f}\n95% CI {lo:+.3f} to {hi:+.3f}\nmedian {s['median_gain']:+.3f}",
                xy=(1.0, 0.02), xycoords="axes fraction", ha="right", va="bottom", fontsize=7, color=TEXT,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": SURFACE, "edgecolor": GRID})

    title = f"{m} per patient: {result.get('label') or variant}"
    sub = f"n = {s['n_patients']}; k = {result.get('personalization_k', result['k'])}, gap {result['gap_h']} h"
    c = result.get("confirmatory")
    if c and c["variant"] == variant and metric == "auroc":
        sub += f"; paired t-test p = {c['p_two_sided']:.3g}"
    title += "\n" + sub
    top_in = 0.95  # room for a two-line title + legends, in inches
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.45 / h + 0.04, top=1 - top_in / h, wspace=0.08)
    fig.suptitle(title, x=0.01, ha="left", va="top", fontsize=9, color=TEXT, y=1 - 0.08 / h)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--metric", default="auroc", choices=sorted(NAMES))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    result = json.loads(a.result.read_text())
    pp = pd.read_csv(a.result.with_name(a.result.stem + "_per_patient.csv")).set_index("patient_id")
    plot(result, pp, a.variant, a.metric, a.out)
    print(f"wrote {a.out.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
