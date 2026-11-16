"""Patient-bootstrap 95% CIs for the event metrics in events.csv (amendment v1.1 A5.2, spec D6).

One value per patient: event sensitivity and false alarms per 24 h for each variant at each target
(1, 2, 5 false alarms per 24 h). For every variant and target this reports
  * the level: mean and median over patients, with a percentile bootstrap CI of the mean;
  * the gain against the reference (generic): variant minus generic per patient, summarized exactly
    as score_primary.py summarizes AUROC gains (mean, median, SD, bootstrap CI, d_z, leave-one-out).
Bootstrap: 10,000 resamples of patients, seed 0, percentile interval (A5), using score_primary's code.
These are estimates, not tests.

The other-patient control is the mean of the two donor seeds per patient (as for AUROC, --average in
score_primary.py). A patient whose sensitivity is undefined for a variant (no seizure in the
denominator) is left out of that variant's numbers; the count is reported.

Input: events.csv from Edward's A7 runner, one row per patient x variant x target, with at least
    patient_id, variant, target_fa_per_24h, n_seizures, test_hours, sensitivity, fa_per_24h
Checks before any statistic: no duplicate rows, every patient has every variant at every target, and
n_seizures and test_hours are the same across variants of a patient (the same test period).

Run only on an events.csv that Sindhya has verified (access log row 52).

Example:
    python code/event_ci.py --events events.csv --out results_v1.1/event_ci.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_primary import N_BOOT, SEED, bootstrap_ci, summarize  # noqa: E402

TARGETS = (1, 2, 5)
VARIANTS = ("generic", "personalized", "background_only", "other_patient_s0", "other_patient_s1", "threshold_only")
AVERAGED = {"other_patient": ("other_patient_s0", "other_patient_s1")}
REPORTED = ("personalized", "background_only", "other_patient", "threshold_only")
METRICS = ("sensitivity", "fa_per_24h")
SAME_PER_PATIENT = ("n_seizures", "test_hours")


def check(ev: pd.DataFrame) -> None:
    need = {"patient_id", "variant", "target_fa_per_24h", *METRICS, *SAME_PER_PATIENT}
    if missing := need - set(ev.columns):
        raise SystemExit(f"events.csv lacks columns {sorted(missing)}")
    key = ["patient_id", "variant", "target_fa_per_24h"]
    if ev.duplicated(key).any():
        raise SystemExit(f"duplicate rows, e.g. {ev[ev.duplicated(key)][key].head(3).to_dict('records')}")
    if bad := set(ev.variant) - set(VARIANTS):
        raise SystemExit(f"unknown variants {sorted(bad)}")
    if bad := set(ev.target_fa_per_24h) - set(TARGETS):
        raise SystemExit(f"unknown targets {sorted(bad)}")
    patients = ev.patient_id.unique()
    full = pd.MultiIndex.from_product([patients, VARIANTS, TARGETS], names=key)
    absent = full.difference(pd.MultiIndex.from_frame(ev[key]))
    if len(absent):
        raise SystemExit(f"{len(absent)} patient x variant x target rows missing, e.g. {list(absent[:3])}")
    for col in SAME_PER_PATIENT:
        spread = ev.groupby("patient_id")[col].nunique()
        if (spread > 1).any():
            raise SystemExit(f"{col} differs across variants for {list(spread[spread > 1].index[:5])}: "
                             "variants were not scored on the same test period")


def per_patient(ev: pd.DataFrame, metric: str, target: int) -> pd.DataFrame:
    """patients x variants table of one metric at one target, with the averaged controls added."""
    t = ev[ev.target_fa_per_24h == target].pivot(index="patient_id", columns="variant", values=metric)
    for name, cols in AVERAGED.items():
        t[name] = t[list(cols)].mean(axis=1, skipna=False)
    return t


def level(values: pd.Series) -> dict:
    v = values.dropna().to_numpy(dtype=float)
    return {"n_patients": int(len(v)), "n_undefined": int(values.isna().sum()),
            "mean": float(v.mean()), "median": float(np.median(v)), "bootstrap_ci95_mean": bootstrap_ci(v)}


def run(ev: pd.DataFrame, reference: str = "generic") -> dict:
    check(ev)
    out = {}
    for metric in METRICS:
        out[metric] = {}
        for target in TARGETS:
            t = per_patient(ev, metric, target)
            res = {"levels": {v: level(t[v]) for v in (reference, *REPORTED)}, "gains_vs_" + reference: {}}
            for v in REPORTED:
                pair = t[[v, reference]].dropna()
                s = summarize(pair[v] - pair[reference])
                s["n_undefined"] = int(len(t) - len(pair))
                res["gains_vs_" + reference][v] = s
            out[metric][str(target)] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="estimate only: event metrics")
    a = ap.parse_args()

    ev = pd.read_csv(a.events, dtype={"patient_id": str})
    stats = run(ev)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    result = {"label": a.label, "date": str(date.today()), "code_commit": head,
              "events_file": str(a.events), "events_sha256": hashlib.sha256(a.events.read_bytes()).hexdigest(),
              "n_patients": int(ev.patient_id.nunique()),
              "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "patient", "interval": "percentile"},
              "averaged_variants": {k: list(v) for k, v in AVERAGED.items()}, "metrics": stats}
    a.out.write_text(json.dumps(result, indent=2) + "\n")

    print(f"{result['n_patients']} patients; events SHA-256 {result['events_sha256']}")
    for metric in METRICS:
        for target in TARGETS:
            r = stats[metric][str(target)]
            g = r["levels"]["generic"]
            print(f"\n{metric} at {target} FA/24h: generic {g['mean']:.3f} "
                  f"[{g['bootstrap_ci95_mean'][0]:.3f}, {g['bootstrap_ci95_mean'][1]:.3f}]")
            for v in REPORTED:
                lv, gn = r["levels"][v], r["gains_vs_generic"][v]
                print(f"  {v:16s} {lv['mean']:.3f} [{lv['bootstrap_ci95_mean'][0]:.3f}, {lv['bootstrap_ci95_mean'][1]:.3f}]"
                      f"  gain {gn['mean_gain']:+.3f} [{gn['bootstrap_ci95_mean'][0]:+.3f}, {gn['bootstrap_ci95_mean'][1]:+.3f}]"
                      f"  n={gn['n_patients']}" + (f" ({gn['n_undefined']} undefined)" if gn["n_undefined"] else ""))


if __name__ == "__main__":
    main()
