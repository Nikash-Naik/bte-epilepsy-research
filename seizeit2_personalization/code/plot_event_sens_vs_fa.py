"""Event sensitivity vs realized false alarms per 24 h (A7, feature model, k=3, 6 h gap).

Official input: event_ci.json from code/event_ci.py run on the frozen events.csv. Before plotting,
the JSON must record events_sha256 = the frozen A7 hash, frozen_input_sha256_verified = true and
43 patients; otherwise the script stops. The other-patient control is the mean of the two donor
seeds, as for AUROC.

--exploratory allows any other input (an event_ci.json from an unverified file, or the patient-
bootstrap CSV from A7_Event_CI_Exploratory_Results.zip). The figure and table are then labelled
EXPLORATORY and never mention the frozen file.

Descriptive only. Points sit at the realized test false-alarm rate, which differs from the nominal
calibration target, so differences between variants are not comparisons at a fixed false-alarm rate.

Writes figs/event_sens_vs_fa.{png,pdf} and event_sens_vs_fa_table.{csv,md} under OUT_DIR.

Usage (from seizeit2_personalization/):
    python code/plot_event_sens_vs_fa.py results_a7_v1.1/event_ci.json results_a7_v1.1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

FROZEN_EVENTS_SHA256 = "ee80a0361a43fa175fd99900e0d0c2c7536d5ce0efa39aa1ab892f47b7f814f4"
EXPECTED_PATIENTS = 43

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
OTHER_PATIENT_MEAN = ("other_patient", "Other-patient, mean of 2 seeds (control)", "#e87ba4", "v", "--")
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
FA_WARNING = ("Calibration targets and realized test false-alarm rates differ: variant differences are "
              "not comparisons at a fixed false-alarm rate.")


def check_official(ec: dict) -> None:
    """Stop unless event_ci.json comes from the frozen 43-patient A7 events.csv."""
    problems = []
    if ec.get("events_sha256") != FROZEN_EVENTS_SHA256:
        problems.append(f"events_sha256 is {ec.get('events_sha256')!r}, expected {FROZEN_EVENTS_SHA256}")
    if ec.get("frozen_input_sha256_verified") is not True:
        problems.append("frozen_input_sha256_verified is not true")
    if ec.get("n_patients") != EXPECTED_PATIENTS:
        problems.append(f"n_patients is {ec.get('n_patients')!r}, expected {EXPECTED_PATIENTS}")
    if problems:
        raise SystemExit("Not the official A7 event_ci.json: " + "; ".join(problems)
                         + ". Use --exploratory only for labelled exploratory figures.")


def load(src: Path, exploratory: bool) -> tuple[pd.DataFrame, list, str]:
    """Return (one row per variant x target, variants to draw, provenance note for the caption)."""
    if src.suffix == ".json":
        ec = json.loads(src.read_text())
        if not exploratory:
            check_official(ec)
        recs = []
        for metric, by_t in ec["metrics"].items():
            for t, r in by_t.items():
                for v, lv in r["levels"].items():
                    recs.append({"variant": v, "target_fa_per_24h": int(t),
                                 f"{metric}_mean_patient_level": lv["mean"],
                                 f"{metric}_ci95_mean_lower": lv["bootstrap_ci95_mean"][0],
                                 f"{metric}_ci95_mean_upper": lv["bootstrap_ci95_mean"][1]})
        wide = pd.DataFrame(recs).groupby(["variant", "target_fa_per_24h"], as_index=False).first()
        variants = [x for x in VARIANTS if not x[0].startswith("other_patient_s")] + [OTHER_PATIENT_MEAN]
        if exploratory:
            note = "EXPLORATORY: input not checked against the frozen events.csv"
        else:
            note = f"event_ci.py, frozen events.csv {FROZEN_EVENTS_SHA256[:8]}, verified"
        return wide, variants, note
    if not exploratory:
        raise SystemExit("A CSV input is the exploratory zip summary; pass --exploratory to plot it.")
    df = pd.read_csv(src)
    wide = df.pivot_table(index=["variant", "target_fa_per_24h"], columns="metric",
                          values=["mean_patient_level", "ci95_mean_lower", "ci95_mean_upper"])
    wide.columns = [f"{m}_{s}" for s, m in wide.columns]
    return wide.reset_index(), list(VARIANTS), "EXPLORATORY: CIs not from event_ci.py"


def write_table(wide: pd.DataFrame, variants: list, note: str, out: Path) -> None:
    rows = []
    for key, label, *_ in variants:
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
    pd.DataFrame(rows).round(3).to_csv(out / "event_sens_vs_fa_table.csv", index=False)
    with open(out / "event_sens_vs_fa_table.md", "w") as f:
        f.write(f"Source: {note}. {FA_WARNING}\n\n")
        f.write("| Variant | Target FA/24 h | Event sensitivity, % (95% CI) | Realized FA/24 h (95% CI) |\n"
                "|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['variant']} | {r['target_fa_per_24h']} | {r['sensitivity_pct']:.1f} "
                    f"({r['sens_ci_lo']:.1f} to {r['sens_ci_hi']:.1f}) | {r['realized_fa_per_24h']:.1f} "
                    f"({r['fa_ci_lo']:.1f} to {r['fa_ci_hi']:.1f}) |\n")


def plot(wide: pd.DataFrame, variants: list, note: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for t in (1, 2, 5):  # nominal calibration targets
        ax.axvline(t, color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.text(t, 101, f"target\n{t}/24 h", ha="center", va="bottom", fontsize=7, color=MUTED)

    for key, label, col, mk, ls in variants:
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
    fig.text(0.02, 0.93,
             "Each line: cut-offs calibrated on training data for 1, 2 and 5 false alarms/24 h (point labels = "
             "target); points sit at the realized\ntest rate. " + FA_WARNING.replace(": ", ":\n", 1)
             + "\nMean across patients; bars = 95% patient-bootstrap CIs (10,000 resamples, seed 0; " + note + ").",
             fontsize=7, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    (out / "figs").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / "figs" / f"event_sens_vs_fa.{ext}", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="event_ci.json (official) or the exploratory zip CSV")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--exploratory", action="store_true",
                    help="allow input other than the verified frozen event_ci.json; output is labelled EXPLORATORY")
    a = ap.parse_args(argv)
    wide, variants, note = load(a.src, a.exploratory)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    write_table(wide, variants, note, a.out_dir)
    plot(wide, variants, note, a.out_dir)
    print("wrote figs/event_sens_vs_fa.{png,pdf} and event_sens_vs_fa_table.{csv,md} to", a.out_dir)


if __name__ == "__main__":
    main()
