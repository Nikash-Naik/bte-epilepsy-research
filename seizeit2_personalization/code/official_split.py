"""Amendment v1.4: official SeizeIT2 split robustness check (exploratory).

Generic LightGBM trained on sub-001..sub-096 (authors' training split); k = 3 personalized and background-only
scored on the primary patients in sub-097..sub-125 (authors' validation split). Estimates only.

  python official_split.py --features F1 F2 --background BG --splits ../splits_exact \
      --recordings ../data_summary/recordings_exact.csv --seizures ../data_summary/seizures.csv \
      --montage --prereg-tag prereg-v1.4 --out ../results_v1.4/official_split_per_patient.csv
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

TRAIN = {f"sub-{i:03d}" for i in range(1, 97)}
HELD_OUT = {f"sub-{i:03d}" for i in range(97, 126)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--seizures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prereg-tag", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--gap", type=int, default=6)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--overlap-rule", choices=["error", "earliest"], default="earliest")
    a = ap.parse_args()

    P.OVERLAP_RULE = a.overlap_rule
    tag_commit = P.check_tag(a.prereg_tag)
    d = P.Data(a.features, a.background, a.splits, a.recordings, a.seizures)
    assert set(d.fold_of) == TRAIN | HELD_OUT, "patient set differs from sub-001..sub-125"
    gen = P.Generic(d, False, a.montage)
    p = d.periods
    eligible = set(p[(p.k == a.k) & (p.gap_h == a.gap) & p.eligible].patient_id)
    cohort = sorted(eligible & P.primary_ids(d) & HELD_OUT)
    train = sorted(TRAIN)
    assert not set(train) & set(cohort)
    t0 = time.time()
    gx, gy, gw = gen.training(train)
    gm = P.fit(gx, gy, gw)
    print(f"generic on {len(train)} training patients, {len(gy):,} windows ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for i, pid in enumerate(cohort, 1):
        feats = d.features(pid)
        mont = d.montage[pid]
        per = d.period(pid, a.k, a.gap)
        bg, seiz = P.patient_data(d, pid, a.k, per, feats)
        t = P.test_windows(d, pid, per, feats)
        y, tx, bx = t.label.to_numpy(), P.matrix(t, mont, a.montage), P.matrix(bg, mont, a.montage)
        rec = dict(patient_id=pid, n_windows=len(t), n_seizure_windows=int((y == 1).sum()),
                   auroc_generic=P.auroc(y, gm.predict_proba(tx)[:, 1]))
        px, py, pw = P.patient_set(bg, seiz, a.w, mont, a.montage)
        rec["auroc_personalized"] = P.auroc(y, P.personalized_model(gx, gy, gw, px, py, pw).predict_proba(tx)[:, 1])
        m = P.fit(pd.concat([gx, bx], ignore_index=True), np.concatenate([gy, np.zeros(len(bg), int)]),
                  np.concatenate([gw, np.full(len(bg), (a.w / 2) / len(bg))]))
        rec["auroc_background_only"] = P.auroc(y, m.predict_proba(tx)[:, 1])
        rows.append(rec)
        print(f"[{i}/{len(cohort)}] {pid} ({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    a.out.with_name(a.out.stem + "_meta.json").write_text(json.dumps(dict(
        amendment="v1.4 official split (exploratory)", prereg_tag=a.prereg_tag, prereg_tag_commit=tag_commit,
        generic_training="sub-001..sub-096", scored=cohort, k=a.k, gap_h=a.gap, w=a.w, montage=a.montage,
        overlap_rule=a.overlap_rule, lgb_params=P.LGB_PARAMS, generic_windows=int(len(gy))), indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
