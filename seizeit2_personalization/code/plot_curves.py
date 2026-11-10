"""k-curve and gap figures (proposal figures 1 and 3): mean per-patient AUROC (or AUPRC) gain
over generic, with patient-bootstrap 95% CIs, for personalized and the two controls.

Inputs: score_primary.py JSON files. Each --panel is TITLE::json1,json2,... (one JSON per x value;
x is read from the JSON: k for --x k, gap_h for --x gap).
    python code/plot_curves.py --x k --panel "All eligible::k1.json,primary.json,k5.json" \
        --panel "Same 28 patients (k=5 test windows)::same_k1.json,same_k3.json,same_k5.json" --out figs/kcurve
    python code/plot_curves.py --x gap --panel "k = 3::primary.json,k3_g12.json,k3_g24.json" --out figs/gap

Colours: first three categorical slots (validated all-pairs on the light surface); each series
also has its own marker and a direct end label, so identity never relies on colour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
SERIES = [("personalized", "Personalized", "#2a78d6", "o"),
          ("background_only", "Background-only", "#eb6834", "s"),
          ("other_patient", "Other-patient seizures", "#1baf7a", "^")]
NAMES = {"auroc": "AUROC", "auprc": "AUPRC"}


def load(path: str, x: str) -> dict:
    r = json.loads(Path(path).read_text())
    if x == "k":
        # the test_k of a same-patient run is 5, but the curve's x is the personalization k
        xv = r.get("personalization_k", r["k"])
    else:
        xv = r["gap_h"]
    return {"x": xv, "n": r["n_patients"], "variants": r["variants"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", choices=["k", "gap"], required=True)
    ap.add_argument("--panel", action="append", required=True, help="TITLE::json1,json2,...")
    ap.add_argument("--metric", default="auroc", choices=sorted(NAMES))
    ap.add_argument("--xvals", help="override x values per point, comma-separated (e.g. 1,3,5 for same-patient)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    panels = []
    for spec in a.panel:
        title, sep, files = spec.partition("::")
        if not sep:
            raise SystemExit(f"--panel must be TITLE::json1,json2,... (got {spec!r})")
        pts = [load(f, a.x) for f in files.split(",")]
        panels.append((title, pts))

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    width = max(5.6, 3.6 * len(panels))
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 3.4), sharey=True, facecolor=SURFACE)
    axes = [axes] if len(panels) == 1 else list(axes)
    m = NAMES[a.metric]
    for ax, (title, pts) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.axhline(0, color=TEXT_2, linewidth=0.9)
        xs = [p["x"] for p in pts]
        if a.xvals:
            xs = [float(v) for v in a.xvals.split(",")]
        offsets = {0: -0.08, 1: 0.0, 2: 0.08}
        span = (max(xs) - min(xs)) or 1
        ends = []
        for j, (key, label, color, marker) in enumerate(SERIES):
            got = [(x, p["variants"][key][a.metric]) for x, p in zip(xs, pts) if key in p["variants"]]
            if not got:
                continue
            xx = [x + offsets[j] * span / 4 for x, _ in got]
            yy = [s["mean_gain"] for _, s in got]
            lo = [s["mean_gain"] - s["bootstrap_ci95_mean"][0] for _, s in got]
            hi = [s["bootstrap_ci95_mean"][1] - s["mean_gain"] for _, s in got]
            ax.errorbar(xx, yy, yerr=[lo, hi], color=color, linewidth=2, marker=marker, markersize=6,
                        markeredgecolor=SURFACE, markeredgewidth=1, elinewidth=1, capsize=0, label=label, zorder=3)
            ends.append([yy[-1], xx[-1], label.split(" ")[0]])
        # end labels: keep at least 11 points apart vertically so close lines don't collide
        ax.figure.canvas.draw()
        to_px = ax.transData.transform
        ends.sort(key=lambda e: e[0])
        ypx = [to_px((e[1], e[0]))[1] for e in ends]
        for i in range(1, len(ypx)):
            ypx[i] = max(ypx[i], ypx[i - 1] + 11 * ax.figure.dpi / 72)
        for (y, x, text), yp in zip(ends, ypx):
            dy = (yp - to_px((x, y))[1]) * 72 / ax.figure.dpi
            ax.annotate(text, xy=(x, y), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=7, color=TEXT)
        ax.set_xticks(xs, [f"{x:g}" for x in xs])
        ax.set_xlim(min(xs) - span * 0.12, max(xs) + span * 0.45)
        ns = [p["n"] for p in pts]
        n_txt = str(ns[0]) if len(set(ns)) == 1 else ", ".join(map(str, ns)) + (" by k" if a.x == "k" else " by gap")
        ax.set_title(f"{title}\n(n = {n_txt})", fontsize=8.5, color=TEXT, loc="left")
        ax.set_xlabel("Personalization seizures (k)" if a.x == "k" else "Minimum recorded-time gap (h)")
    axes[0].set_ylabel(f"Mean {m} gain vs generic (95% CI)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.13), ncol=3, frameon=False, fontsize=7.5,
                   labelcolor=TEXT, handletextpad=0.3, columnspacing=1.0)
    fig.subplots_adjust(left=0.62 / width, right=0.98, top=0.74, bottom=0.15, wspace=0.12)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(a.out.with_suffix(ext), dpi=200, facecolor=SURFACE)
    print(f"wrote {a.out.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
