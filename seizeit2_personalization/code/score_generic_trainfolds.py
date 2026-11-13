"""Generic-model scores on training-fold patients' full recordings (amendment v1.1 A7 cut-off data).

A7: the generic cut-off is "the lowest cut-off giving <= r postprocessed false alarms per 24 h,
pooled over training-fold patients' recorded hours". For each outer fold f, this refits the generic
model exactly as `personalize.py score` does (same Generic training, per-patient rule, run-wise montage)
and scores EVERY window of every patient in the other four folds. Each patient therefore gets one score
column per generic model whose training folds include them (4 columns; the column for their own fold is
absent by construction).

Output: <out>/sub-XXX.parquet with run, start_s, label, generic_fold{f} (f != patient's fold), plus
<out>/meta.json. Scores primary-43 windows with models trained on those patients' folds, so it requires
an existing prereg tag.

Usage (from seizeit2_personalization/):
    python code/score_generic_trainfolds.py --features F1 F2 --background BG --splits splits_exact \
        --recordings data_summary/recordings_exact.csv --seizures data_summary/seizures.csv \
        --montage --prereg-tag prereg-v1.1 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import personalize as P


def runwise_matrix(d: P.Data, pid: str, df: pd.DataFrame, use_montage: bool) -> pd.DataFrame:
    x = df[P.FEATS].astype(np.float32).replace([np.inf, -np.inf], np.nan)
    if use_montage:
        lookup = d.rec[d.rec.patient_id == pid].set_index("run").montage
        values = df.run.map(lookup)
        assert not values.isna().any() and values.isin(P.MONTAGES).all(), f"{pid}: montage lookup failed"
        x["montage"] = pd.Categorical(values.to_numpy(), categories=P.MONTAGES)
    return x.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--seizures", type=Path, required=True)
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--prereg-tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tag_commit = P.check_tag(a.prereg_tag)
    d = P.Data(a.features, a.background, a.splits, a.recordings, a.seizures)
    gen = P.Generic(d, a.strict, a.montage)
    folds = sorted(set(d.fold_of.values()))
    t0 = time.time()
    models = {}
    for f in folds:
        gx, gy, gw = gen.training([q for q, ff in d.fold_of.items() if ff != f])
        models[f] = P.fit(gx, gy, gw)
        print(f"generic model for outer fold {f} fitted ({time.time() - t0:.0f}s)", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    for i, pid in enumerate(sorted(d.fold_of), 1):
        df = d.features(pid)
        x = runwise_matrix(d, pid, df, a.montage)
        out = df[["run", "start_s", "label"]].reset_index(drop=True).copy()
        for f in folds:
            if d.fold_of[pid] != f:  # patient is in this model's training folds
                out[f"generic_fold{f}"] = models[f].predict_proba(x)[:, 1].astype(np.float32)
        out.to_parquet(a.out / f"{pid}.parquet", index=False)
        n_rows += len(out)
        print(f"[{i}/{len(d.fold_of)}] {pid}: {len(out):,} windows ({time.time() - t0:.0f}s)", flush=True)
    meta = {"purpose": "A7 generic cut-off data: generic scores on training-fold patients' full recordings",
            "prereg_tag": a.prereg_tag, "prereg_tag_commit": tag_commit, "strict": a.strict, "montage": a.montage,
            "lgb_params": P.LGB_PARAMS, "n_patients": len(d.fold_of), "n_rows": n_rows,
            "columns": "generic_fold{f}: score from the generic model of outer fold f (trained on folds != f)"}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"done: {n_rows:,} windows in {a.out}")


if __name__ == "__main__":
    main()
