"""Week 3 scoring: per-patient AUROC/AUPRC gains, paired t-test and patient-bootstrap CI.

Implements prereg v1.0 Sections 8-9 (+ amendment v1.1 A5 for AUPRC):
  * one value per patient: metric(variant) - metric(reference) on IDENTICAL test windows;
    windows are never pooled across patients
  * confirmatory test (one variant, AUROC only): two-sided paired t-test, alpha 0.05
  * every gain: mean, median, SD, and a 95% percentile bootstrap CI over patients
    (10,000 resamples, seed 0)
  * other-patient control: metric averaged over the two donor-seed columns per patient (--average)
  * outlier check: leave-one-patient-out influence on the mean (median and per-patient values
    are always reported)

Input: one row per test window, wide format:
    patient_id, run, start_s, label, <score column per model> ...
(.csv, .csv.gz or .parquet). Every score column must be present on every row, which is what
"identical test windows" means.

Safety: refuses to score any primary-43 patient unless --allow-primary and --prereg-tag name an
existing git tag (the frozen protocol).

Example (pilot, k=1):
    python code/score_primary.py --scores pilot_scores.csv.gz --reference generic \
        --variants k1 background_only --confirmatory k1 --k 1 --gap 6 \
        --recordings data_summary/recordings_exact.csv --splits splits_exact --out pilot_primary.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

WIN_S = 2.0
N_BOOT = 10_000
SEED = 0
ALPHA = 0.05


# ---------- metrics (numpy only; tests compare against scikit-learn) ----------

def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (equals sklearn roc_auc_score)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("AUROC undefined: need both classes")
    _, inv, cnt = np.unique(np.asarray(s, dtype=float), return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(cnt) - (cnt - 1) / 2.0  # average 1-based rank of each tied block
    r = avg_rank[inv]
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auprc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision, step-wise over distinct thresholds (equals sklearn average_precision_score)."""
    y = np.asarray(y).astype(bool)
    if y.sum() == 0:
        raise ValueError("AUPRC undefined: no positive windows")
    order = np.argsort(-np.asarray(s), kind="mergesort")
    ys, ss = y[order], np.asarray(s)[order]
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]  # last index of each distinct score
    tp = np.cumsum(ys)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


METRICS = {"auroc": auroc, "auprc": auprc}


# ---------- statistics ----------

def bootstrap_ci(gains: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gains), size=(n_boot, len(gains)))
    means = gains[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_t(gains: np.ndarray) -> dict:
    from scipy import stats  # required only for the confirmatory p-value
    res = stats.ttest_1samp(gains, 0.0)  # identical to ttest_rel(variant, reference)
    return {"test": "two-sided paired t-test (one-sample t on per-patient gains)",
            "t": float(res.statistic), "df": int(len(gains) - 1), "p_two_sided": float(res.pvalue),
            "alpha": ALPHA, "reject_H0": bool(res.pvalue < ALPHA)}


def loo_influence(gains: pd.Series) -> dict:
    n = len(gains)
    total = gains.sum()
    without = (total - gains) / (n - 1)
    worst = (without - gains.mean()).abs().idxmax()
    return {"most_influential_patient": worst, "gain_of_that_patient": float(gains[worst]),
            "mean_without_that_patient": float(without[worst]),
            "sign_flips_without_one_patient": bool(np.sign(without[worst]) != np.sign(gains.mean())),
            "range_of_loo_means": [float(without.min()), float(without.max())]}


def summarize(gains: pd.Series) -> dict:
    g = gains.to_numpy(dtype=float)
    return {"n_patients": int(len(g)), "mean_gain": float(g.mean()), "median_gain": float(np.median(g)),
            "sd_gain": float(g.std(ddof=1)) if len(g) > 1 else None,
            "bootstrap_ci95_mean": bootstrap_ci(g), "bootstrap": {"resamples": N_BOOT, "seed": SEED,
                                                                 "unit": "patient", "interval": "percentile"},
            "n_improved": int((g > 0).sum()), "n_worse": int((g < 0).sum()), "n_equal": int((g == 0).sum()),
            "dz": float(g.mean() / g.std(ddof=1)) if len(g) > 1 and g.std(ddof=1) > 0 else None,
            "leave_one_out": loo_influence(gains) if len(g) > 2 else None}


# ---------- test-window validation against the frozen periods ----------

def eligible_periods(splits: Path, k: int, gap: int) -> pd.DataFrame:
    p = pd.read_csv(splits / "periods_k.csv")
    p = p[(p.k == k) & (p.gap_h == gap) & (p.eligible.astype(str).str.lower() == "true")]
    return p.set_index("patient_id")


def primary_ids(splits: Path) -> set[str]:
    return set(eligible_periods(splits, 3, 6).index)


def check_windows(df: pd.DataFrame, rec: pd.DataFrame, per: pd.DataFrame) -> dict:
    """Every window lies inside its patient's frozen test period; patients are eligible."""
    rec = rec.sort_values(["patient_id", "run"]).copy()
    rec["run_start_s"] = rec.groupby("patient_id").duration_s.cumsum() - rec.duration_s
    d = df.merge(rec[["patient_id", "run", "run_start_s", "duration_s"]], on=["patient_id", "run"],
                 how="left", validate="many_to_one")
    problems = {}
    not_eligible = sorted(set(d.patient_id) - set(per.index))
    if not_eligible:
        problems["patients_not_eligible_at_this_k_gap"] = not_eligible
    unknown_run = d.duration_s.isna()
    if unknown_run.any():
        problems["windows_in_unknown_runs"] = int(unknown_run.sum())
    d = d[~unknown_run & d.patient_id.isin(per.index)]
    t0 = d.run_start_s + d.start_s
    start = d.patient_id.map(per.test_start_h * 3600.0)
    end = d.patient_id.map(per.test_end_h * 3600.0)
    before = t0 < start - 1e-6
    after = t0 + WIN_S > end + 1e-6
    outside_run = d.start_s + WIN_S > d.duration_s + 1e-6
    for name, mask in (("windows_before_test_start", before), ("windows_after_test_end", after),
                       ("windows_past_run_end", outside_run)):
        if mask.any():
            problems[name] = {"n": int(mask.sum()),
                              "patients": sorted(d.loc[mask, "patient_id"].unique().tolist())[:10]}
    return {"status": "PASS" if not problems else "FAIL", "problems": problems}


# ---------- main computation ----------

def per_patient(df: pd.DataFrame, reference: str, variants: list[str],
                averages: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """averages: name -> score columns whose per-patient METRICS are averaged (e.g. the two donor
    seeds of the other-patient control, prereg v1.0 Section 6: 'averaged per patient')."""
    averages = averages or {}
    cols = [reference, *variants, *[c for cs in averages.values() for c in cs]]
    rows = []
    for pid, g in df.groupby("patient_id", sort=True):
        y = g["label"].to_numpy()
        row = {"patient_id": pid, "n_windows": len(g), "n_seizure_windows": int(y.sum())}
        for m, fn in METRICS.items():
            for col in dict.fromkeys(cols):
                row[f"{m}_{col}"] = fn(y, g[col].to_numpy(dtype=float))
            for name, cs in averages.items():
                row[f"{m}_{name}"] = float(np.mean([row[f"{m}_{c}"] for c in cs]))
            for v in [*variants, *averages]:
                row[f"{m}_gain_{v}"] = row[f"{m}_{v}"] - row[f"{m}_{reference}"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("patient_id")


def load_scores(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def run(df: pd.DataFrame, reference: str, variants: list[str], confirmatory: str | None,
        averages: dict[str, list[str]] | None = None) -> tuple[dict, pd.DataFrame]:
    averages = averages or {}
    clash = set(averages) & {reference, *variants, *df.columns}
    if clash:
        raise SystemExit(f"--average names clash with columns/variants: {sorted(clash)}")
    score_cols = list(dict.fromkeys([reference, *variants, *[c for cs in averages.values() for c in cs]]))
    need = ["patient_id", "run", "start_s", "label", *score_cols]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"score file missing columns: {missing}")
    df = df[need].copy()
    df["patient_id"] = df["patient_id"].map(lambda p: p if str(p).startswith("sub-") else f"sub-{str(p).zfill(3)}")
    if df[score_cols].isna().any().any():
        raise SystemExit("some windows lack a score for some model: test windows are not identical")
    if df.duplicated(["patient_id", "run", "start_s"]).any():
        raise SystemExit("duplicate (patient_id, run, start_s) windows")
    if not df["label"].isin([0, 1]).all():
        raise SystemExit("labels must be 0/1")
    cls = df.groupby("patient_id")["label"].agg(["sum", "count"])
    bad = cls[(cls["sum"] == 0) | (cls["sum"] == cls["count"])]
    if len(bad):
        raise SystemExit(f"patients without both classes in the test windows (AUROC undefined; "
                         f"prereg Section 8 makes them ineligible): {sorted(bad.index)}")
    pp = per_patient(df, reference, variants, averages)
    out: dict = {"reference": reference, "averaged_variants": averages, "variants": {}}
    for v in [*variants, *averages]:
        out["variants"][v] = {m: summarize(pp[f"{m}_gain_{v}"]) for m in METRICS}
    if confirmatory:
        out["confirmatory"] = {"variant": confirmatory, "metric": "auroc",
                               **paired_t(pp[f"auroc_gain_{confirmatory}"].to_numpy(dtype=float))}
    out["generic_auroc_distribution"] = {
        "median": float(pp[f"auroc_{reference}"].median()),
        "min": float(pp[f"auroc_{reference}"].min()), "max": float(pp[f"auroc_{reference}"].max()),
        "n_at_or_above_0.97": int((pp[f"auroc_{reference}"] >= 0.97).sum())}
    return out, pp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--reference", default="generic")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--confirmatory", help="variant tested by the paired t-test (primary: personalized k=3)")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--gap", type=int, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="JSON output; per-patient CSV written next to it")
    ap.add_argument("--allow-primary", action="store_true")
    ap.add_argument("--prereg-tag", help="git tag of the frozen protocol; required with --allow-primary")
    ap.add_argument("--average", nargs="*", default=[], metavar="NAME=COL1,COL2",
                    help="variant whose per-patient metric is the mean over score columns, "
                         "e.g. other_patient=other_patient_s0,other_patient_s1")
    ap.add_argument("--personalization-k", type=int,
                    help="k used for personalization when it differs from the test-window --k (same-patient k-curve)")
    ap.add_argument("--label", default="", help="free text, e.g. 'exploratory pilot, Group B'")
    a = ap.parse_args()

    if a.confirmatory and a.confirmatory not in a.variants:
        raise SystemExit("--confirmatory must be one of --variants")
    df = load_scores(a.scores)
    df["patient_id"] = df["patient_id"].map(lambda p: p if str(p).startswith("sub-") else f"sub-{str(p).zfill(3)}")

    prim = primary_ids(a.splits) & set(df.patient_id)
    tag_commit = None
    if prim:
        if not a.allow_primary or not a.prereg_tag:
            raise SystemExit(f"{len(prim)} primary-43 patients in the score file; refusing without "
                             f"--allow-primary --prereg-tag <frozen tag>")
        r = subprocess.run(["git", "rev-parse", f"{a.prereg_tag}^{{commit}}"], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"git tag {a.prereg_tag!r} not found")
        tag_commit = r.stdout.strip()

    windows = check_windows(df, pd.read_csv(a.recordings), eligible_periods(a.splits, a.k, a.gap))
    if windows["status"] != "PASS":
        print(json.dumps(windows, indent=2))
        raise SystemExit("test windows do not match the frozen test periods")

    averages = {}
    for spec in a.average:
        name, _, cols = spec.partition("=")
        if not name or not cols:
            raise SystemExit(f"bad --average {spec!r}; expected NAME=COL1,COL2")
        averages[name] = cols.split(",")
    out, pp = run(df, a.reference, a.variants, a.confirmatory, averages)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"label": a.label, "date": str(date.today()), "k": a.k, "gap_h": a.gap,
           "personalization_k": a.personalization_k or a.k,
           "n_patients": int(len(pp)), "n_windows": int(len(df)),
           "primary_patients_scored": sorted(prim), "prereg_tag": a.prereg_tag, "prereg_tag_commit": tag_commit,
           "code_commit": head, "scores_file": str(a.scores),
           "scores_sha256": hashlib.sha256(a.scores.read_bytes()).hexdigest(),
           "test_window_check": windows, **out}
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    pp.to_csv(a.out.with_name(a.out.stem + "_per_patient.csv"))
    c = out.get("confirmatory")
    s = out["variants"][a.confirmatory or a.variants[0]]["auroc"]
    print(f"n={s['n_patients']} mean AUROC gain {s['mean_gain']:+.4f} "
          f"(95% CI {s['bootstrap_ci95_mean'][0]:+.4f} to {s['bootstrap_ci95_mean'][1]:+.4f}), "
          f"median {s['median_gain']:+.4f}" + (f", p={c['p_two_sided']:.4g}" if c else ""))


if __name__ == "__main__":
    main()
