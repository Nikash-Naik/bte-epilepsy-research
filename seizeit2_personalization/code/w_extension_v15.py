"""Amendment v1.5 L1: extend the LightGBM personalization-weight grid below w = 1 (exploratory).

  rehearse  nested rehearsal rows for w in {0.25, 0.5}, built exactly as personalize.py rehearsal
            (same nested 3-fold generic models, same patients, same windows). Check: the generic AUROC of
            every (outer fold, patient) must equal the v1.1 rehearsal table.
  select    per outer fold, argmax of mean rehearsal gain over w in {0.25, 0.5, 1, 5, 10, 20} (v1.1 rows for
            1-20 + the new rows), ties to the smaller w (as v1.1).
  score     the 43 primary patients at each requested w (personalized and background-only, k = 3, 6 h,
            native T_3 windows, full fold generic model). Check: generic AUROC equals v1.1 per patient.

  python w_extension_v15.py rehearse --features F1 F2 --background BG --splits ../splits_exact \
      --recordings ../data_summary/recordings_exact.csv --seizures ../data_summary/seizures.csv --montage \
      --prereg-tag prereg-v1.5 --v11-rehearsal V11.csv --out EXT.csv
  python w_extension_v15.py select --v11-rehearsal V11.csv --ext EXT.csv --out sel.json
  python w_extension_v15.py score  ... (data args) --prereg-tag prereg-v1.5 --w 0.25 0.5 --out per_patient.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personalize as P  # noqa: E402

W_NEW = (0.25, 0.5)
W_ALL = (0.25, 0.5, 1, 5, 10, 20)
TIE = 1e-12


def data_args(ap):
    for n in ("--background", "--splits", "--recordings", "--seizures"):
        ap.add_argument(n, type=Path, required=True)
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--prereg-tag", required=True)


def rehearse(a) -> None:
    P.OVERLAP_RULE = "earliest"
    P.check_tag(a.prereg_tag)
    d = P.Data(a.features, a.background, a.splits, a.recordings, a.seizures)
    v11 = pd.read_csv(a.v11_rehearsal)
    ref = v11.drop_duplicates(["outer_fold", "patient_id"]).set_index(["outer_fold", "patient_id"]).auroc_generic
    eligible = sorted(P.primary_ids(d))
    gen = P.Generic(d, False, a.montage)
    nested, cache, rows, t0 = {}, {}, [], time.time()
    done = set()
    if a.out.exists():
        prev = pd.read_csv(a.out)
        rows = list(prev.itertuples(index=False, name=None))
        done = set(zip(prev.outer_fold, prev.patient_id, prev.w))
    for f in sorted(set(d.fold_of.values())):
        for pid in [q for q in eligible if d.fold_of[q] != f]:
            if all((f, pid, w) in done for w in W_NEW):
                continue
            g = d.fold_of[pid]
            key = frozenset({f, g})
            if key not in nested:
                nested.clear()  # one nested generic model in memory at a time
                train = [q for q, ff in d.fold_of.items() if ff not in key]
                gx, gy, gw = gen.training(train)
                nested[key] = (gx, gy, gw, P.fit(gx, gy, gw))
            gx, gy, gw, gm = nested[key]
            if pid not in cache:
                cache.clear()
                per = d.period(pid, 3, 6)
                feats = d.features(pid)
                bg, seiz = P.patient_data(d, pid, 3, per, feats)
                t = P.test_windows(d, pid, per, feats)
                cache[pid] = (bg, seiz, t, P.matrix(t, d.montage[pid], a.montage))
            bg, seiz, t, tx = cache[pid]
            y = t.label.to_numpy()
            a_gen = P.auroc(y, gm.predict_proba(tx)[:, 1])
            assert abs(a_gen - ref[(f, pid)]) <= 1e-12, f"fold {f} {pid}: generic AUROC differs from v1.1 rehearsal"
            for w in W_NEW:
                if (f, pid, w) in done:
                    continue
                px, py, pw = P.patient_set(bg, seiz, w, d.montage[pid], a.montage)
                a_p = P.auroc(y, P.personalized_model(gx, gy, gw, px, py, pw).predict_proba(tx)[:, 1])
                rows.append((f, pid, g, w, f"{f};{g}", a_gen, a_p))
            pd.DataFrame(rows, columns=v11.columns).to_csv(a.out, index=False)  # resumable
            print(f"outer fold {f}: rehearsed {pid} ({time.time() - t0:.0f}s)", flush=True)  # no scores printed
    print(f"wrote {a.out} ({len(rows)} rows); generic AUROC matched v1.1 for every pair")


def select(a) -> None:
    v11, ext = pd.read_csv(a.v11_rehearsal), pd.read_csv(a.ext)
    r = pd.concat([v11, ext], ignore_index=True).assign(gain=lambda x: x.auroc_personalized - x.auroc_generic)
    assert not r.duplicated(["outer_fold", "patient_id", "w"]).any(), "duplicate rows"
    n = r.groupby(["outer_fold", "patient_id"]).w.nunique()
    assert (n == len(W_ALL)).all(), "every rehearsal pair needs all six w"
    out = {}
    for f, sub in r.groupby("outer_fold"):
        means = sub.groupby("w").gain.mean().reindex(W_ALL)
        best = means.max()
        out[str(int(f))] = {"w": float(min(w for w in W_ALL if means[w] >= best - TIE)),
                            "n_rehearsal_patients": int(sub.patient_id.nunique()),
                            "mean_gain_by_w": {str(w): float(m) for w, m in means.items()}}
    res = {"rule": "per outer fold argmax mean rehearsal gain over w in {0.25,0.5,1,5,10,20}; ties to smaller w",
           "v11_rehearsal_sha256": hashlib.sha256(a.v11_rehearsal.read_bytes()).hexdigest(),
           "ext_sha256": hashlib.sha256(a.ext.read_bytes()).hexdigest(), "folds": out}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({f: v["w"] for f, v in out.items()}))


def score(a) -> None:
    P.OVERLAP_RULE = "earliest"
    P.check_tag(a.prereg_tag)
    d = P.Data(a.features, a.background, a.splits, a.recordings, a.seizures)
    v11 = pd.read_csv(a.v11_primary).set_index("patient_id")
    gen = P.Generic(d, False, a.montage)
    p = d.periods
    cohort = sorted(set(p[(p.k == 3) & (p.gap_h == 6) & p.eligible].patient_id) & P.primary_ids(d))
    assert len(cohort) == 43
    models, rows, t0 = {}, [], time.time()
    for i, pid in enumerate(cohort, 1):
        f = d.fold_of[pid]
        if f not in models:
            models.clear()
            gx, gy, gw = gen.training([q for q, ff in d.fold_of.items() if ff != f])
            models[f] = (gx, gy, gw, P.fit(gx, gy, gw))
        gx, gy, gw, gm = models[f]
        feats, mont = d.features(pid), d.montage[pid]
        per = d.period(pid, 3, 6)
        bg, seiz = P.patient_data(d, pid, 3, per, feats)
        t = P.test_windows(d, pid, per, feats)
        y, tx, bx = t.label.to_numpy(), P.matrix(t, mont, a.montage), P.matrix(bg, mont, a.montage)
        rec = {"patient_id": pid, "fold": f, "auroc_generic": P.auroc(y, gm.predict_proba(tx)[:, 1])}
        assert abs(rec["auroc_generic"] - v11.loc[pid, "auroc_generic"]) <= 1e-12, f"{pid}: generic differs from v1.1"
        for w in a.w:
            px, py, pw = P.patient_set(bg, seiz, w, mont, a.montage)
            rec[f"auroc_personalized_w{w:g}"] = P.auroc(y, P.personalized_model(gx, gy, gw, px, py, pw).predict_proba(tx)[:, 1])
            m = P.fit(pd.concat([gx, bx], ignore_index=True), np.concatenate([gy, np.zeros(len(bg), int)]),
                      np.concatenate([gw, np.full(len(bg), (w / 2) / len(bg))]))
            rec[f"auroc_background_only_w{w:g}"] = P.auroc(y, m.predict_proba(tx)[:, 1])
        rows.append(rec)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"[{i}/43] {pid} ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {a.out}; generic AUROC matched v1.1 for all 43")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rehearse")
    data_args(r)
    r.add_argument("--v11-rehearsal", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("select")
    for n in ("--v11-rehearsal", "--ext", "--out"):
        s.add_argument(n, type=Path, required=True)
    c = sub.add_parser("score")
    data_args(c)
    c.add_argument("--w", type=float, nargs="+", required=True)
    c.add_argument("--v11-primary", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"rehearse": rehearse, "select": select, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
