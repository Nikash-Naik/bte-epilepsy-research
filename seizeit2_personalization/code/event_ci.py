"""Patient-bootstrap 95% CIs for the frozen A7 event metrics (v1.1 A5.2, spec D6).

One value per patient; 10,000 patient-bootstrap resamples, seed 0, percentile
intervals. This is a read-only summary of already-scored events.csv, not an
EEG scorer, alarm calibration, or a confirmatory hypothesis test.

Official analysis requires an exact SHA-256 match to the frozen 43-patient,
774-row A7 output. Use --allow-unverified-events only for labelled exploratory
runs with other, separately verified files. No protected re-scoring is performed.

Example:
    python code/event_ci.py --events seizeit2_personalization/results_a7_v1.1/events.csv \\
        --out event_ci.json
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
EXPECTED_PRIMARY_SHA256 = "ee80a0361a43fa175fd99900e0d0c2c7536d5ce0efa39aa1ab892f47b7f814f4"
EXPECTED_PRIMARY_PATIENTS = 43
EXPECTED_PRIMARY_ROWS = EXPECTED_PRIMARY_PATIENTS * len(VARIANTS) * len(TARGETS)
FROZEN_REPO_EVENTS_PATH = "seizeit2_personalization/results_a7_v1.1/events.csv"


def check(ev: pd.DataFrame, *, require_primary: bool = False) -> None:
    """Refuse incomplete, incoherent, or non-finite patient-level event results."""
    need = {"patient_id", "variant", "target_fa_per_24h", *METRICS,
            *SAME_PER_PATIENT, "n_detected", "n_false_alarms"}
    if missing := need - set(ev.columns):
        raise SystemExit(f"events.csv lacks columns {sorted(missing)}")
    if ev.empty or ev.patient_id.isna().any() or ev.patient_id.astype(str).str.strip().eq("").any():
        raise SystemExit("empty events.csv or missing patient_id")
    if ev.variant.isna().any() or ev.target_fa_per_24h.isna().any():
        raise SystemExit("missing variant or target")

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
    if require_primary and (len(patients) != EXPECTED_PRIMARY_PATIENTS or len(ev) != EXPECTED_PRIMARY_ROWS):
        raise SystemExit(f"official primary needs {EXPECTED_PRIMARY_PATIENTS} patients and "
                         f"{EXPECTED_PRIMARY_ROWS} rows; got {len(patients)} and {len(ev)}")

    numeric = ("n_seizures", "test_hours", "sensitivity", "fa_per_24h",
               "n_detected", "n_false_alarms")
    for col in numeric:
        try:
            v = pd.to_numeric(ev[col], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"{col} contains non-numeric values") from exc
        if not np.isfinite(v).all():
            raise SystemExit(f"{col} contains non-finite or missing values")

    ns = ev.n_seizures.to_numpy(dtype=float)
    nd = ev.n_detected.to_numpy(dtype=float)
    nf = ev.n_false_alarms.to_numpy(dtype=float)
    hours = ev.test_hours.to_numpy(dtype=float)
    sens = ev.sensitivity.to_numpy(dtype=float)
    fa = ev.fa_per_24h.to_numpy(dtype=float)
    if np.any(ns <= 0) or np.any(ns != np.floor(ns)):
        raise SystemExit("n_seizures must be a positive integer for the primary event cohort")
    if np.any(nd < 0) or np.any(nd > ns) or np.any(nd != np.floor(nd)):
        raise SystemExit("n_detected must be an integer between zero and n_seizures")
    if np.any(nf < 0) or np.any(nf != np.floor(nf)):
        raise SystemExit("n_false_alarms must be a nonnegative integer")
    if np.any(hours <= 0):
        raise SystemExit("test_hours must be positive")
    if np.any(sens < 0) or np.any(sens > 1):
        raise SystemExit("sensitivity must lie in [0,1]")
    if np.any(fa < 0):
        raise SystemExit("fa_per_24h cannot be negative")
    if not np.allclose(sens, nd / ns, rtol=1e-9, atol=1e-10):
        raise SystemExit("sensitivity does not match n_detected / n_seizures")
    if not np.allclose(fa, 24.0 * nf / hours, rtol=1e-9, atol=1e-10):
        raise SystemExit("fa_per_24h does not match 24 * n_false_alarms / test_hours")

    for col in SAME_PER_PATIENT:
        spread = ev.groupby("patient_id")[col].nunique(dropna=False)
        if (spread > 1).any():
            raise SystemExit(f"{col} differs across variants for {list(spread[spread > 1].index[:5])}: "
                             "variants were not scored on the same test period")


def per_patient(ev: pd.DataFrame, metric: str, target: int) -> pd.DataFrame:
    """Patient x variant table with the two other-patient donor metrics averaged."""
    t = ev[ev.target_fa_per_24h == target].pivot(index="patient_id", columns="variant", values=metric)
    for name, cols in AVERAGED.items():
        t[name] = t[list(cols)].mean(axis=1, skipna=False)
    return t


def level(values: pd.Series) -> dict:
    v = values.to_numpy(dtype=float)
    if not len(v) or not np.isfinite(v).all():
        raise SystemExit("undefined or non-finite event-level input; refusing NaN CI")
    return {"n_patients": int(len(v)), "n_undefined": 0,
            "mean": float(v.mean()), "median": float(np.median(v)),
            "bootstrap_ci95_mean": bootstrap_ci(v)}


def run(ev: pd.DataFrame, reference: str = "generic", *, require_primary: bool = False) -> dict:
    if reference != "generic":
        raise SystemExit("reference must be generic for this preregistered A7 comparison")
    check(ev, require_primary=require_primary)
    out = {}
    for metric in METRICS:
        out[metric] = {}
        for target in TARGETS:
            t = per_patient(ev, metric, target)
            res = {"levels": {v: level(t[v]) for v in (reference, *REPORTED)},
                   "gains_vs_" + reference: {}}
            for v in REPORTED:
                pair = t[[v, reference]]
                if pair.isna().any().any() or not np.isfinite(pair.to_numpy(dtype=float)).all():
                    raise SystemExit("undefined or non-finite paired event metric")
                s = summarize(pair[v] - pair[reference])
                s["n_undefined"] = 0
                res["gains_vs_" + reference][v] = s
            out[metric][str(target)] = res
    return out


def code_commit_from_script_repo() -> str:
    repo = Path(__file__).resolve().parents[2]
    root = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                          capture_output=True, text=True)
    if root.returncode != 0 or Path(root.stdout.strip()).resolve() != repo:
        raise SystemExit(f"could not verify Git repository root containing event_ci.py: {repo}")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    if head.returncode != 0 or len(head.stdout.strip()) != 40:
        raise SystemExit("could not determine code commit for event_ci.py")
    return head.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="estimate only: event metrics")
    ap.add_argument("--allow-unverified-events", action="store_true",
                    help="EXPLORATORY ONLY: permit an events.csv that differs from the frozen A7 SHA-256")
    a = ap.parse_args()

    source_hash = hashlib.sha256(a.events.read_bytes()).hexdigest()
    verified = source_hash == EXPECTED_PRIMARY_SHA256
    if not verified and not a.allow_unverified_events:
        raise SystemExit(f"Refusing unverified A7 events.csv: got SHA-256 {source_hash}; "
                         f"expected {EXPECTED_PRIMARY_SHA256}. "
                         "Use --allow-unverified-events ONLY for labelled exploratory data.")
    ev = pd.read_csv(a.events, dtype={"patient_id": str})
    stats = run(ev, require_primary=not a.allow_unverified_events)
    head = code_commit_from_script_repo()
    label = a.label if not a.allow_unverified_events else f"EXPLORATORY / UNVERIFIED INPUT: {a.label}"
    result = {"label": label, "date": str(date.today()), "code_commit": head,
              "events_file": str(a.events),
              "events_repo_path": FROZEN_REPO_EVENTS_PATH if verified else None,
              "events_sha256": source_hash, "frozen_input_sha256_verified": verified,
              "n_patients": int(ev.patient_id.nunique()),
              "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "patient", "interval": "percentile"},
              "averaged_variants": {k: list(v) for k, v in AVERAGED.items()}, "metrics": stats}
    # Reject non-standard NaN and Infinity values instead of generating invalid JSON.
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(payload)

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
                      f"  n={gn['n_patients']}")


if __name__ == "__main__":
    main()
