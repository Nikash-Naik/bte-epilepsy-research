"""Synthetic end-to-end test of make_folds.py and leak_checks.py.

    cd code && python -I tests/test_pipeline.py        (or: python -m pytest tests)

Builds a fake 60-patient dataset, generates splits, builds a CLEAN fit manifest that must
pass every check, then injects each kind of leak and checks that the matching check FAILS.
Uses no real data.
"""
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import leak_checks as L  # noqa: E402
import make_folds as M  # noqa: E402
import seizeit2_protocol as P  # noqa: E402


def synth(n=60, seed=1):
    rng = random.Random(seed)
    rec, sz = [], []
    for i in range(n):
        pid = f"sub-{i:03d}"
        side = rng.choice(["L", "R"])
        n_runs = rng.randint(8, 30)
        n_sz = rng.choice([0, 1, 2, 3, 4, 5, 6, 8])
        runs = list(range(1, n_runs + 1))
        for r in runs:
            m = side if rng.random() > 0.03 else ("R" if side == "L" else "L")
            rec.append(dict(patient_id=pid, run=r, duration_s=rng.randint(3600, 3 * 3600), montage=m))
        for _ in range(n_sz):
            sz.append(dict(patient_id=pid, run=rng.choice(runs[: max(2, int(len(runs) * 0.7))]), onset_s=rng.randint(300, 3000), duration_s=rng.randint(20, 120)))
    rec, sz = pd.DataFrame(rec), pd.DataFrame(sz)
    # no two seizures closer than 5 min within a run
    sz = sz.sort_values(["patient_id", "run", "onset_s"])
    sz = sz[~((sz.groupby(["patient_id", "run"])["onset_s"].diff() < 300))]
    return rec.reset_index(drop=True), sz.reset_index(drop=True)


def clean_fits(rec, sz, folds, donors, periods, n_pat=8):
    """Windows a correct training pipeline would use, for a few primary-eligible patients."""
    rng = np.random.default_rng(0)
    fold_of = dict(zip(folds["patient_id"], folds["fold"]))
    elig = periods[(periods["eligible"]) & (periods["gap_h"] == 6)]
    rows = []
    fid = 0
    chosen = elig[elig["k"] == 3]["patient_id"].tolist()[:n_pat]
    all_pids = folds["patient_id"].tolist()

    def add(fit, pid, k, variant, role, source, wpid, run, t0, t1, seiz, seed=None, outer=None):
        rows.append(dict(fit_id=fit, test_patient=pid, k=k, variant=variant, role=role, source=source,
                         patient_id=wpid, run=run, t0_s=t0, t1_s=t1, is_seizure=seiz, seed=seed, outer_fold=outer, qc_ok=1))

    for pid in chosen:
        k = 3
        r, s = P.patient_recordings(rec, pid), P.patient_seizures(sz, pid)
        last_run, _ = P.personalization_period(r, s, k)
        iv = P.masked_intervals(r, s, k)
        first_k = s[s.seizure_no <= k]
        train_other = [q for q in all_pids if fold_of[q] != fold_of[pid]][:5]
        for variant in ("generic", "personalized", "background_only", "other_patient"):
            fid += 1
            fit = f"fit{fid}"
            for q in train_other:  # generic data
                add(fit, pid, k, variant, "train", "generic", q, 1, 0, 2, 0)
            if variant == "generic":
                continue
            # own background: windows in P_k that avoid masked intervals and the first-k seizures
            for run in r[r.run <= last_run]["run"]:
                add(fit, pid, k, variant, "train", "own", pid, int(run), 0, 2, 0)
            if variant == "personalized":
                for _, z in first_k.iterrows():
                    add(fit, pid, k, variant, "train", "own", pid, int(z.run), z.onset_s, z.onset_s + 2, 1)
            if variant == "other_patient":
                for seed in P.DONOR_SEEDS:
                    d = donors[(donors.patient_id == pid) & (donors.k == k) & (donors.seed == seed)].donor_id.iloc[0]
                    sd = P.patient_seizures(sz, d)
                    for _, z in sd[sd.seizure_no <= k].iterrows():
                        add(fit, pid, k, variant, "train", "donor", d, int(z.run), z.onset_s, z.onset_s + 2, 1, seed=seed)
        # cut-off from P_k only
        fid += 1
        add(f"fit{fid}", pid, k, "threshold_only", "cutoff", "own", pid, int(r.run.iloc[0]), 0, 2, 0)
    # tuning loop for outer fold 0: training-fold patients only
    nsz = sz.groupby('patient_id').size()
    tune_pats = [q for q in all_pids if fold_of[q] != 0 and nsz.get(q, 0) >= 1][:4]
    for q in tune_pats:
        fid += 1
        add(f"fit{fid}", q, 1, "personalized", "tune", "own", q, int(P.patient_recordings(rec, q).run.iloc[0]), 0, 2, 0, outer=0)
    f = pd.DataFrame(rows)
    # masked-interval collisions in the clean set: drop any own window that overlaps a mask
    return f


def drop_masked(f, rec, sz):
    keep = pd.Series(True, index=f.index)
    for (pid, k), g in f[f.source == "own"].groupby(["test_patient", "k"]):
        k = int(k)
        r, s = P.patient_recordings(rec, pid), P.patient_seizures(sz, pid)
        iv = P.masked_intervals(r, s, k)
        if len(iv):
            g2 = g.reset_index(names="_i")
            hit = L._overlap(g2, iv, ["run"])["_i"].unique()
            keep[hit] = False
    return f[keep].reset_index(drop=True)


def statuses(rec, sz, splits, fits, pilot=None):
    res = L.run_all(rec, sz, splits, fits, pilot, None)
    return {k.split()[0]: v[0] for k, v in res.items()}, res


def main():
    rec, sz = synth()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rec.to_csv(td / "rec.csv", index=False)
        sz.to_csv(td / "sz.csv", index=False)
        rec2, sz2 = P.load_inputs(str(td / "rec.csv"), str(td / "sz.csv"))
        periods = M.build_periods(rec2, sz2)
        folds = M.build_folds(rec2, periods)
        donors = M.build_donors(rec2, sz2, periods, folds)
        sp = td / "splits"
        sp.mkdir()
        periods.to_csv(sp / "periods_k.csv", index=False)
        folds.to_csv(sp / "folds.csv", index=False)
        donors.to_csv(sp / "donors.csv", index=False)

        # --- make_folds sanity
        assert folds["fold"].nunique() == 5
        assert folds["fold"].value_counts().max() - folds["fold"].value_counts().min() <= 1
        assert folds["patient_id"].is_unique and len(folds) == rec["patient_id"].nunique()
        n_prim = int(periods[(periods.k == 3) & (periods.gap_h == 6)].eligible.sum())
        assert n_prim >= 8, f"synthetic data has too few eligible patients ({n_prim})"
        # monotone: stricter gap / larger k never adds patients
        c = periods.groupby(["k", "gap_h"]).eligible.sum()
        for k in P.KS:
            assert c[(k, 6)] >= c[(k, 12)] >= c[(k, 24)], c
        # donors: other fold, never self
        fo = dict(zip(folds.patient_id, folds.fold))
        dd = donors[donors.donor_id != ""]
        assert all(fo[a] != fo[b] and a != b for a, b in zip(dd.patient_id, dd.donor_id))
        # determinism
        assert M.build_donors(rec2, sz2, periods, folds).equals(donors)
        assert M.build_folds(rec2, periods).equals(folds)

        # --- clean manifest passes
        fits = drop_masked(clean_fits(rec2, sz2, folds, donors, periods), rec2, sz2)
        st, res = statuses(rec2, sz2, sp, fits, pilot=["sub-999"])
        print({k: v for k, v in st.items()})
        for key in ("1", "2", "3", "4", "5", "6", "7"):
            assert st[key] == L.PASS, (key, res)
        assert st["8"] == L.SKIP

        # --- manifest check
        L.write_manifest(sp, None)
        assert L.check_8_manifest(sp, None)[0] == L.PASS
        (sp / "folds.csv").write_text((sp / "folds.csv").read_text() + " ")
        assert L.check_8_manifest(sp, None)[0] == L.FAIL
        folds.to_csv(sp / "folds.csv", index=False)

        # --- injected leaks must be caught
        pid = fits[fits.source == "own"].test_patient.iloc[0]
        r, s = P.patient_recordings(rec2, pid), P.patient_seizures(sz2, pid)
        last_run, _ = P.personalization_period(r, s, 3)
        base = fits.iloc[0]

        def inject(**row):
            full = {c: base[c] for c in fits.columns}
            full.update(row)
            return pd.concat([fits, pd.DataFrame([full])], ignore_index=True)

        # 1: test patient's window enters as generic data
        bad = inject(test_patient=pid, patient_id=pid, source="generic", variant="personalized", k=3)
        assert statuses(rec2, sz2, sp, bad)[0]["1"] == L.FAIL
        # 1b: generic training uses a patient from own fold
        same_fold = [q for q in folds.patient_id if fo[q] == fo[pid] and q != pid][0]
        bad = inject(test_patient=pid, patient_id=same_fold, source="generic", variant="generic", k=0)
        assert statuses(rec2, sz2, sp, bad)[0]["1"] == L.FAIL
        # 2: test-period window used in training
        late_run = int(r.run.max())
        if late_run > last_run:
            bad = inject(test_patient=pid, patient_id=pid, source="own", variant="personalized", k=3, run=late_run, role="train", is_seizure=0)
            assert statuses(rec2, sz2, sp, bad)[0]["2"] == L.FAIL
            bad = inject(test_patient=pid, patient_id=pid, source="own", variant="threshold_only", k=3, run=late_run, role="cutoff", is_seizure=0)
            assert statuses(rec2, sz2, sp, bad)[0]["2"] == L.FAIL
        # 3: wrong donor, then donor from own fold, then non-first-k donor seizure
        d_ok = donors[(donors.patient_id == pid) & (donors.k == 3) & (donors.seed == 0)].donor_id.iloc[0]
        other = [q for q in folds.patient_id if q not in (d_ok, pid) and fo[q] != fo[pid]][0]
        bad = inject(test_patient=pid, patient_id=other, source="donor", variant="other_patient", k=3, seed=0, is_seizure=1)
        assert statuses(rec2, sz2, sp, bad)[0]["3"] == L.FAIL
        sd = P.patient_seizures(sz2, d_ok)
        if len(sd) > 3:
            z = sd[sd.seizure_no == 4].iloc[0]
            bad = inject(test_patient=pid, patient_id=d_ok, source="donor", variant="other_patient", k=3, seed=0,
                         run=int(z.run), t0_s=z.onset_s, t1_s=z.onset_s + 2, is_seizure=1)
            assert statuses(rec2, sz2, sp, bad)[0]["3"] == L.FAIL
        # 5: tuning touches the held-out outer fold
        held = [q for q in folds.patient_id if fo[q] == 0][0]
        bad = inject(test_patient=held, patient_id=held, source="own", variant="personalized", role="tune", outer_fold=0, k=1, run=1)
        assert statuses(rec2, sz2, sp, bad)[0]["5"] == L.FAIL
        # 6: masked seizure window, and QC-failed window, and background-only with a seizure window
        masked = None
        for q in fits[fits.source == "own"].test_patient.unique():
            rq, sq = P.patient_recordings(rec2, q), P.patient_seizures(sz2, q)
            iv = P.masked_intervals(rq, sq, 3)
            if len(iv):
                masked = (q, iv.iloc[0])
                break
        if masked:
            q, m = masked
            bad = inject(test_patient=q, patient_id=q, source="own", variant="personalized", k=3,
                         run=int(m.run), t0_s=m.lo_s + 5, t1_s=m.lo_s + 7, is_seizure=0)
            assert statuses(rec2, sz2, sp, bad)[0]["6"] == L.FAIL
        bad = inject(qc_ok=0)
        assert statuses(rec2, sz2, sp, bad)[0]["6"] == L.FAIL
        z1 = s[s.seizure_no == 1].iloc[0]
        bad = inject(test_patient=pid, patient_id=pid, source="own", variant="background_only", k=3,
                     run=int(z1.run), t0_s=z1.onset_s, t1_s=z1.onset_s + 2, is_seizure=1)
        assert statuses(rec2, sz2, sp, bad)[0]["6"] == L.FAIL
        # 7: pilot overlap
        prim = periods[(periods.k == 3) & (periods.gap_h == 6) & periods.eligible].patient_id.iloc[0]
        assert statuses(rec2, sz2, sp, fits, pilot=[prim])[0]["7"] == L.FAIL
        # 4: corrupt the periods file
        pf = pd.read_csv(sp / "periods_k.csv")
        i = pf.index[pf.eligible][0]
        pf.loc[i, "test_first_run"] = int(pf.loc[i, "pers_last_run"])
        pf.to_csv(sp / "periods_k.csv", index=False)
        assert statuses(rec2, sz2, sp, fits)[0]["4"] == L.FAIL
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
