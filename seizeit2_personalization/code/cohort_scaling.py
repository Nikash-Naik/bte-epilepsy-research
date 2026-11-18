"""Exploratory amendment v1.2-CS: generic cohort-size scaling of the k=3 personalization gain.

Runs inside seizeit2_personalization/code/ next to personalize.py and reuses its data loading,
personalization rule, weights, LightGBM parameters and prereg-tag check unchanged. The ONLY change
from the v1.1 primary run is that, for each outer fold, the generic model is trained on a random
subset of n training-fold patients instead of all of them. The same subset is used inside the
personalized and background-only fits (they are refits on generic data + patient data).

Design (fixed in the amendment, not here):
  sizes      10, 25, 50 (100 = v1.1 primary, reused; --sizes 100 re-runs it as a reproduction check)
  draws      5 per size; subsets are NESTED: draw r takes one random permutation of the fold's
             training pool (seeded by seed_base, r, fold) and uses its first n patients
  pool       training-fold patients with at least one seizure window in background_subsample/
  test       the 43 primary patients, native T_3 windows, k=3, gap 6 h, w=1, montage on, strict off
  outputs    per-patient AUROC for generic, personalized, background_only (other_patient optional)

Writes one CSV per (size, draw) into --out-dir and skips any that already exist, so the run can be
stopped and resumed. No p-values are computed anywhere.

Example (from seizeit2_personalization/code/):
  python cohort_scaling.py --features <features dirs> --background <background_subsample dir> \
      --splits <splits_exact dir> --recordings <recordings.csv> --seizures <seizures.csv> \
      --out-dir ../results_v1.2_cohort_scaling --prereg-tag prereg-v1.2-cs --montage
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


def training_pool(d: P.Data, gen: P.Generic, fold: int) -> list[str]:
    """Training-fold patients (fold != f) whose generic training rows contain seizure windows."""
    pool = []
    for q in sorted(pid for pid, f in d.fold_of.items() if f != fold):
        _, y = gen.patient_rows(q)
        if (y == 1).any():
            pool.append(q)
    return pool


def subset(pool: list[str], n: int, draw: int, fold: int, seed_base: int) -> list[str]:
    """Nested random subset: first n of one permutation per (draw, fold). n >= len(pool) -> all."""
    if n >= len(pool):
        return list(pool)
    rng = np.random.default_rng([seed_base, draw, fold])
    perm = rng.permutation(len(pool))
    return sorted(pool[i] for i in perm[:n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--seizures", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prereg-tag", required=True, help="git tag of the committed cohort-scaling amendment")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 25, 50])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=20261116)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--gap", type=int, default=6)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--other-patient", action="store_true", help="also fit the two donor controls (doubles cost)")
    ap.add_argument("--overlap-rule", choices=["error", "earliest"], default="earliest")
    ap.add_argument("--patients", nargs="*", help="restrict to these primary patients (timing test only)")
    a = ap.parse_args()

    P.OVERLAP_RULE = a.overlap_rule
    tag_commit = P.check_tag(a.prereg_tag)
    d = P.Data(a.features, a.background, a.splits, a.recordings, a.seizures)
    gen = P.Generic(d, a.strict, a.montage)
    k, gap = a.k, a.gap
    p = d.periods
    eligible = set(p[(p.k == k) & (p.gap_h == gap) & p.eligible].patient_id)
    cohort = sorted(eligible & P.primary_ids(d))
    if a.patients:
        cohort = [q for q in cohort if q in set(a.patients)]
    if not a.patients:
        assert len(cohort) == 43, f"expected the 43 primary patients, got {len(cohort)}"
    donors = None
    if a.other_patient:
        dn = pd.read_csv(a.splits / "donors.csv", keep_default_na=False)
        donors = dn[dn.k == k].set_index(["patient_id", "seed"]).donor_id.to_dict()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    by_fold: dict[int, list[str]] = {}
    for pid in cohort:
        by_fold.setdefault(d.fold_of[pid], []).append(pid)
    pools = {f: training_pool(d, gen, f) for f in by_fold}

    # Patient-side data is identical for every (size, draw): build it once.
    cache = {}
    t0 = time.time()
    for pid in cohort:
        feats = d.features(pid)
        per = d.period(pid, k, gap)
        bg, seiz = P.patient_data(d, pid, k, per, feats)
        t = P.test_windows(d, pid, per, feats)
        mont = d.montage[pid]
        cache[pid] = dict(
            y=t.label.to_numpy(), tx=P.matrix(t, mont, a.montage), bx=P.matrix(bg, mont, a.montage),
            n_bg=len(bg), pset=P.patient_set(bg, seiz, a.w, mont, a.montage),
            donor_sets=[P.patient_set(bg, P.donor_seizures(d, donors[(pid, s)], k, mont), a.w, mont, a.montage)
                        for s in (0, 1)] if donors else None)
    print(f"cached {len(cohort)} patients ({time.time() - t0:.0f}s)", flush=True)

    manifest = []
    for n in a.sizes:
        for r in range(a.draws if n < max(len(v) for v in pools.values()) else 1):
            out = a.out_dir / f"cs_n{n:03d}_d{r}.csv"
            if out.exists():
                print(f"skip {out.name} (exists)", flush=True)
                continue
            rows = []
            for f, pids in sorted(by_fold.items()):
                train = subset(pools[f], n, r, f, a.seed_base)
                manifest.append(dict(n=n, draw=r, fold=f, n_train=len(train), train_patients=" ".join(train)))
                gx, gy, gw = gen.training(train)
                gm = P.fit(gx, gy, gw)
                for pid in pids:
                    c = cache[pid]
                    rec = dict(n=n, draw=r, fold=f, n_train=len(train), patient_id=pid,
                               n_pos=int((c["y"] == 1).sum()), n_neg=int((c["y"] == 0).sum()),
                               generic=P.auroc(c["y"], gm.predict_proba(c["tx"])[:, 1]))
                    px, py, pw = c["pset"]
                    rec["personalized"] = P.auroc(c["y"], P.personalized_model(gx, gy, gw, px, py, pw)
                                                  .predict_proba(c["tx"])[:, 1])
                    m = P.fit(pd.concat([gx, c["bx"]], ignore_index=True),
                              np.concatenate([gy, np.zeros(c["n_bg"], int)]),
                              np.concatenate([gw, np.full(c["n_bg"], (a.w / 2) / c["n_bg"])]))
                    rec["background_only"] = P.auroc(c["y"], m.predict_proba(c["tx"])[:, 1])
                    if c["donor_sets"]:
                        for s, (dx, dy, dw) in enumerate(c["donor_sets"]):
                            rec[f"other_patient_s{s}"] = P.auroc(
                                c["y"], P.personalized_model(gx, gy, gw, dx, dy, dw).predict_proba(c["tx"])[:, 1])
                    rows.append(rec)
                print(f"n={n} draw={r} fold={f}: {len(pids)} patients ({time.time() - t0:.0f}s elapsed)", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"wrote {out}", flush=True)

    mpath = a.out_dir / "cs_training_subsets.csv"
    if manifest:
        old = pd.read_csv(mpath) if mpath.exists() else None
        pd.concat([old, pd.DataFrame(manifest)] if old is not None else [pd.DataFrame(manifest)]).to_csv(mpath, index=False)
    (a.out_dir / "cs_meta.json").write_text(json.dumps(dict(
        amendment="v1.2-CS cohort-size scaling (exploratory)", prereg_tag=a.prereg_tag, prereg_tag_commit=tag_commit,
        sizes=a.sizes, draws=a.draws, seed_base=a.seed_base, k=k, gap_h=gap, w=a.w, montage=a.montage,
        strict=a.strict, other_patient=a.other_patient, overlap_rule=a.overlap_rule, lgb_params=P.LGB_PARAMS,
        pool_sizes={int(f): len(v) for f, v in pools.items()}, n_patients=len(cohort)), indent=2) + "\n")


if __name__ == "__main__":
    main()
