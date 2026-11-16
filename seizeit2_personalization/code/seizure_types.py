"""Seizure-type breakdown of the window-level gains: effect sizes with 95% CIs, no tests (prereg §8).

Definition (agreed with Sindhya, 2026-11-15):
  * Each test seizure window gets its seizure's type. A window inside two overlapping annotations
    belongs to the earlier-onset seizure (amendment A3c), as for the labels.
  * For a patient and a type: AUROC (and AUPRC) on that type's seizure windows against ALL of the
    patient's test background windows, for generic and each variant; gain = variant - generic.
  * Per type: mean of the per-patient gains over patients who have that type in their test period,
    with score_primary.summarize (patient bootstrap, 10,000 resamples, seed 0, percentile CI).
  * Only types with at least --min-patients (5) patients are summarized; the others are listed with
    their patient counts only.
  * Run once per model (LightGBM primary scores, CBraMod scores_k3_g6_t3.parquet).
Descriptive only: a patient appears under every type they have, so the types are not independent.

Types (--level):
  group (default)  ILAE 2017 onset/awareness class from the eventType code: focal aware (sz_foc_a_*),
                   focal impaired awareness (sz_foc_ia*), focal unknown awareness (sz_foc_ua*),
                   focal to bilateral tonic-clonic (sz_foc_f2b), unknown onset (sz_uo*)
  exact            the eventType code as annotated (25 codes; most have too few patients)

Same safety and window checks as score_primary.py: primary-43 patients need --allow-primary and
--prereg-tag, and every window must lie in its frozen test period.

Example (CBraMod, from seizeit2_personalization/):
    python code/seizure_types.py --scores $OUT/scores_k3_g6_t3.parquet --reference generic \
        --variants personalized background_only --average other_patient=other_patient_s0,other_patient_s1 \
        --k 3 --gap 6 --seizures data_summary/seizures.csv --recordings data_summary/recordings_exact.csv \
        --splits splits_exact --allow-primary --prereg-tag prereg-v1.1 \
        --label "seizure types: CBraMod k=3" --out $OUT/seizure_types_k3.json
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
import score_primary as S  # noqa: E402

GROUPS = {"a": "focal aware", "ia": "focal impaired awareness", "ua": "focal unknown awareness",
          "f2b": "focal to bilateral tonic-clonic"}
EPS = 1e-6


def seizure_group(code: str) -> str:
    parts = code.split("_")
    if parts[:2] == ["sz", "uo"]:
        return "unknown onset"
    if parts[:2] == ["sz", "foc"] and len(parts) > 2 and parts[2] in GROUPS:
        return GROUPS[parts[2]]
    raise SystemExit(f"eventType {code!r} fits no type group")


def assign_types(df: pd.DataFrame, sz: pd.DataFrame, level: str) -> pd.Series:
    """Type of the seizure each seizure window lies in (earliest onset, A3c); None for background."""
    sz = sz.copy()
    sz["type"] = sz.eventType if level == "exact" else sz.eventType.map(seizure_group)
    pos = df.loc[df.label == 1, ["patient_id", "run", "start_s"]].reset_index()
    m = pos.merge(sz[["patient_id", "run", "onset_s", "duration_s", "type"]], on=["patient_id", "run"])
    inside = (m.onset_s <= m.start_s + EPS) & (m.start_s + S.WIN_S <= m.onset_s + m.duration_s + EPS)
    first = m[inside].sort_values("onset_s").drop_duplicates("index").set_index("index").type
    unmatched = pos.loc[~pos["index"].isin(first.index)]
    if len(unmatched):
        raise SystemExit(f"{len(unmatched)} seizure windows lie in no annotated seizure, e.g. "
                         f"{unmatched.head(3).drop(columns='index').to_dict('records')}")
    out = pd.Series(None, index=df.index, dtype=object)
    out.loc[first.index] = first
    return out


def run(df: pd.DataFrame, sz: pd.DataFrame, reference: str, variants: list[str],
        averages: dict[str, list[str]], level: str = "group", min_patients: int = 5) -> tuple[dict, pd.DataFrame]:
    types = assign_types(df, sz, level)
    out, tables = {}, []
    for t in sorted(types.dropna().unique()):
        has_t = df.patient_id.isin(df.loc[types == t, "patient_id"].unique())
        sub = df[has_t & ((df.label == 0) | (types == t))]  # only patients with this type
        pp = S.per_patient(sub, reference, variants, averages)
        res = {"n_patients": int(len(pp)), "n_seizure_windows": int(pp.n_seizure_windows.sum())}
        if len(pp) >= min_patients:
            for m in S.METRICS:
                res[m] = {v: S.summarize(pp[f"{m}_gain_{v}"]) for v in [*variants, *averages]}
        else:
            res["not_summarized"] = f"fewer than {min_patients} patients"
        out[t] = res
        tables.append(pp.assign(seizure_type=t))
    return out, pd.concat(tables) if tables else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--reference", default="generic")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--average", nargs="*", default=[], metavar="NAME=COL1,COL2")
    ap.add_argument("--k", type=int, required=True, help="k of the test windows")
    ap.add_argument("--gap", type=int, required=True)
    ap.add_argument("--seizures", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--level", choices=("group", "exact"), default="group")
    ap.add_argument("--min-patients", type=int, default=5)
    ap.add_argument("--allow-primary", action="store_true")
    ap.add_argument("--prereg-tag")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    df = S.load_scores(a.scores)
    df["patient_id"] = df["patient_id"].map(lambda p: p if str(p).startswith("sub-") else f"sub-{str(p).zfill(3)}")
    prim = S.primary_ids(a.splits) & set(df.patient_id)
    tag_commit = None
    if prim:
        if not a.allow_primary or not a.prereg_tag:
            raise SystemExit(f"{len(prim)} primary-43 patients in the score file; refusing without "
                             f"--allow-primary --prereg-tag <frozen tag>")
        r = subprocess.run(["git", "rev-parse", f"{a.prereg_tag}^{{commit}}"], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"git tag {a.prereg_tag!r} not found")
        tag_commit = r.stdout.strip()
    windows = S.check_windows(df, pd.read_csv(a.recordings), S.eligible_periods(a.splits, a.k, a.gap))
    if windows["status"] != "PASS":
        print(json.dumps(windows, indent=2))
        raise SystemExit("test windows do not match the frozen test periods")

    averages = {}
    for spec in a.average:
        name, _, cols = spec.partition("=")
        averages[name] = cols.split(",")
    sz = pd.read_csv(a.seizures)
    res, pp = run(df, sz, a.reference, a.variants, averages, a.level, a.min_patients)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"label": a.label, "date": str(date.today()), "k": a.k, "gap_h": a.gap, "level": a.level,
           "min_patients": a.min_patients, "reference": a.reference, "averaged_variants": averages,
           "n_patients": int(df.patient_id.nunique()), "primary_patients_scored": sorted(prim),
           "prereg_tag": a.prereg_tag, "prereg_tag_commit": tag_commit, "code_commit": head,
           "scores_file": str(a.scores), "scores_sha256": hashlib.sha256(a.scores.read_bytes()).hexdigest(),
           "seizures_sha256": hashlib.sha256(a.seizures.read_bytes()).hexdigest(),
           "test_window_check": windows, "types": res}
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    pp.to_csv(a.out.with_name(a.out.stem + "_per_patient.csv"))

    main_v = a.variants[0]
    for t, r in res.items():
        if "auroc" in r:
            s = r["auroc"][main_v]
            print(f"{t:34s} n={r['n_patients']:>2}  {main_v} AUROC gain {s['mean_gain']:+.4f} "
                  f"[{s['bootstrap_ci95_mean'][0]:+.4f}, {s['bootstrap_ci95_mean'][1]:+.4f}]")
        else:
            print(f"{t:34s} n={r['n_patients']:>2}  not summarized ({r['not_summarized']})")


if __name__ == "__main__":
    main()
