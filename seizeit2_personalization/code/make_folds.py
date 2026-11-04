"""Generate splits/folds.csv, splits/periods_k.csv, splits/donors.csv and a counts table.

Usage:
    python code/make_folds.py --recordings data_summary/recordings.csv \
        --seizures data_summary/seizures.csv --out splits/

This reads seizure times for ALL patients (needed to define eligibility). Log the run in
logs/access_log.md. It does not score any model.

Protocol (prereg.md Sections 3-6), all [DECISION] items marked:
  folds   5 folds over all patients; stratified by (eligible at k=3, 6 h) x electrode side;
          seeded shuffle within stratum (seed 0); round-robin across folds.   [DECISION]
  donors  per (test patient, k, seed in {0,1}): uniform draw among patients in a different
          fold, same electrode side in their own P_k, with >= k seizures; RNG seeded by
          (seed, patient_id, k).                                              [DECISION]
"""
from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import pandas as pd

import seizeit2_protocol as P


def build_periods(rec, sz) -> pd.DataFrame:
    rows = []
    for pid in sorted(rec["patient_id"].unique()):
        for k in P.KS:
            for gap in P.GAPS_H:
                rows.append(P.compute_period(rec, sz, pid, k, gap))
    df = pd.DataFrame(rows)

    # Common test period (same-patient k-curve): the k=5 native test period, applied at k=1,3,5.
    k5 = df[df["k"] == 5].set_index(["patient_id", "gap_h"])
    common = []
    for _, row in df.iterrows():
        key = (row["patient_id"], row["gap_h"])
        ok = bool(k5.loc[key, "eligible"]) and bool(row["eligible"])
        common.append(
            (ok,
             k5.loc[key, "test_first_run"] if ok else "",
             k5.loc[key, "test_last_run"] if ok else "")
        )
    df["common_defined"] = [c[0] for c in common]
    df["common_first_run"] = [c[1] for c in common]
    df["common_last_run"] = [c[2] for c in common]
    return df


def build_folds(rec, periods) -> pd.DataFrame:
    prim = periods[(periods["k"] == P.PRIMARY_K) & (periods["gap_h"] == P.PRIMARY_GAP_H)]
    elig = dict(zip(prim["patient_id"], prim["eligible"]))
    pids = sorted(rec["patient_id"].unique())
    strata: dict = {}
    for pid in pids:
        strata.setdefault((bool(elig[pid]), P.patient_side(rec, pid)), []).append(pid)
    rng = random.Random(P.FOLD_SEED)
    order = []
    for key in sorted(strata, key=lambda t: (not t[0], str(t[1]))):  # eligible strata first
        members = sorted(strata[key])
        rng.shuffle(members)
        order.extend(members)
    # round-robin over the concatenated, stratum-ordered list keeps each stratum spread
    # across folds and keeps fold sizes within 1 of each other
    folds = pd.DataFrame({"patient_id": order, "fold": [i % P.N_FOLDS for i in range(len(order))]})
    folds["primary_eligible_k3_6h"] = folds["patient_id"].map(elig)
    folds["side"] = folds["patient_id"].map(lambda p: P.patient_side(rec, p))
    return folds.sort_values("patient_id").reset_index(drop=True)


def build_donors(rec, sz, periods, folds) -> pd.DataFrame:
    fold_of = dict(zip(folds["patient_id"], folds["fold"]))
    # donor candidates by k: need >= k seizures and a single electrode side across P_k
    cand_side: dict = {}
    for pid in sorted(rec["patient_id"].unique()):
        r, s = P.patient_recordings(rec, pid), P.patient_seizures(sz, pid)
        for k in P.KS:
            pp = P.personalization_period(r, s, k)
            if pp is None:
                continue
            sides = set(r[r["run"] <= pp[0]]["montage"])
            if len(sides) == 1:
                cand_side[(pid, k)] = next(iter(sides))
    rows = []
    elig = periods[periods["eligible"]][["patient_id", "k"]].drop_duplicates()
    for _, e in elig.iterrows():
        pid, k = e["patient_id"], int(e["k"])
        side = cand_side.get((pid, k))
        pool = sorted(
            q for (q, kk), sd in cand_side.items()
            if kk == k and q != pid and sd == side and fold_of[q] != fold_of[pid]
        )
        for seed in P.DONOR_SEEDS:
            if not pool:
                rows.append(dict(patient_id=pid, k=k, seed=seed, donor_id="", n_candidates=0))
                continue
            rng = random.Random(f"{seed}|{pid}|{k}")
            rows.append(dict(patient_id=pid, k=k, seed=seed, donor_id=rng.choice(pool), n_candidates=len(pool)))
    return pd.DataFrame(rows)


def people_left(periods) -> pd.DataFrame:
    g = periods.groupby(["k", "gap_h"])
    out = g["eligible"].sum().rename("eligible").reset_index()
    reasons = (
        periods[~periods["eligible"]].groupby(["k", "gap_h", "reason"]).size().unstack(fill_value=0).reset_index()
    )
    return out.merge(reasons, on=["k", "gap_h"], how="left")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", required=True)
    ap.add_argument("--seizures", required=True)
    ap.add_argument("--out", default="splits")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rec, sz = P.load_inputs(a.recordings, a.seizures)
    periods = build_periods(rec, sz)
    folds = build_folds(rec, periods)
    donors = build_donors(rec, sz, periods, folds)
    counts = people_left(periods)

    periods.to_csv(out / "periods_k.csv", index=False)
    folds.to_csv(out / "folds.csv", index=False)
    donors.to_csv(out / "donors.csv", index=False)
    counts.to_csv(out / "people_left_check.csv", index=False)

    print(f"patients: {len(folds)}; folds sizes: {folds['fold'].value_counts().sort_index().to_dict()}")
    print("eligible per (k, gap) -- compare with the proposal (43 / 28 / 37 / 27) and Tanishq's people_left.csv:")
    print(counts[["k", "gap_h", "eligible"]].to_string(index=False))
    print("eligible k=3, 6 h per fold:",
          folds[folds["primary_eligible_k3_6h"]]["fold"].value_counts().sort_index().to_dict())
    miss = donors[donors["donor_id"] == ""]
    if len(miss):
        print(f"WARNING: {len(miss)} (patient, k, seed) rows have no donor candidates; see donors.csv")
    for f in ("folds.csv", "periods_k.csv", "donors.csv"):
        print(f"sha256 {f}: {sha256(out / f)}")


if __name__ == "__main__":
    main()
