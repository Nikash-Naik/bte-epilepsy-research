"""Amendment v1.3 R1: same-28 k-curve with background held fixed at P_1 (exploratory).

For each patient eligible at k = 5 (gap 6 h), scored on the native T_5 test windows:
  generic, background-only (P_1 background, one fit), personalized at k = 1, 3, 5
  (P_1 background + windows of the first k seizures). Everything else as in personalize.py score.
Check: at k = 1 the design equals the v1.1 same-k1 run, so its AUROCs must match
results_v1.1/estimates_same_k1_per_patient.csv.

  python kcurve_matched_bg.py --features F1 F2 --background BG --splits ../splits_exact \
      --recordings ../data_summary/recordings_exact.csv --seizures ../data_summary/seizures.csv \
      --montage --prereg-tag prereg-v1.3 --out ../results_v1.3/kcurve_matched_bg_per_patient.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personalize as P  # noqa: E402

KS = (1, 3, 5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--seizures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prereg-tag", required=True)
    ap.add_argument("--gap", type=int, default=6)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--overlap-rule", choices=["error", "earliest"], default="earliest")
    a = ap.parse_args()

    P.OVERLAP_RULE = a.overlap_rule
    tag_commit = P.check_tag(a.prereg_tag)
    d = P.Data(a.features, a.background, a.splits, a.recordings, a.seizures)
    gen = P.Generic(d, False, a.montage)
    p = d.periods
    el = lambda kk: set(p[(p.k == kk) & (p.gap_h == a.gap) & p.eligible].patient_id)  # noqa: E731
    cohort = sorted(el(1) & el(3) & el(5))
    assert len(cohort) == 28, f"expected the 28 same-k patients, got {len(cohort)}"

    models, rows, t0 = {}, [], time.time()
    for i, pid in enumerate(cohort, 1):
        f = d.fold_of[pid]
        if f not in models:
            train = [q for q, ff in d.fold_of.items() if ff != f]
            gx, gy, gw = gen.training(train)
            models[f] = (gx, gy, gw, P.fit(gx, gy, gw))
        gx, gy, gw, gm = models[f]
        feats = d.features(pid)
        mont = d.montage[pid]
        per1, per5 = d.period(pid, 1, a.gap), d.period(pid, 5, a.gap)
        bg, _ = P.patient_data(d, pid, 1, per1, feats)            # fixed background: P_1, k=1 masking
        t = P.test_windows(d, pid, per5, feats)                    # common T_5 test windows
        y, tx = t.label.to_numpy(), P.matrix(t, mont, a.montage)
        bx = P.matrix(bg, mont, a.montage)
        rec = dict(patient_id=pid, fold=f, n_windows=len(t), n_seizure_windows=int((y == 1).sum()),
                   n_background_windows=len(bg), background_hours=round(len(bg) / 3600, 3),
                   auroc_generic=P.auroc(y, gm.predict_proba(tx)[:, 1]))
        m = P.fit(pd.concat([gx, bx], ignore_index=True), np.concatenate([gy, np.zeros(len(bg), int)]),
                  np.concatenate([gw, np.full(len(bg), (a.w / 2) / len(bg))]))
        rec["auroc_background_only"] = P.auroc(y, m.predict_proba(tx)[:, 1])
        for k in KS:
            _, seiz = P.patient_data(d, pid, k, d.period(pid, k, a.gap), feats)  # first k seizures
            px, py, pw = P.patient_set(bg, seiz, a.w, mont, a.montage)
            rec[f"auroc_personalized_k{k}"] = P.auroc(y, P.personalized_model(gx, gy, gw, px, py, pw)
                                                       .predict_proba(tx)[:, 1])
        rows.append(rec)
        print(f"[{i}/{len(cohort)}] {pid} ({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    a.out.with_name(a.out.stem + "_meta.json").write_text(json.dumps(dict(
        amendment="v1.3 R1 matched-background k-curve (exploratory)", prereg_tag=a.prereg_tag,
        prereg_tag_commit=tag_commit, gap_h=a.gap, w=a.w, montage=a.montage, overlap_rule=a.overlap_rule,
        lgb_params=P.LGB_PARAMS, n_patients=len(out), test_windows="native T_5",
        background="P_1 background, k=1 masking, identical for k=1,3,5"), indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
