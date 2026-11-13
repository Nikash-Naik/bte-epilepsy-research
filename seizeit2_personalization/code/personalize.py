"""LightGBM personalization pipeline (prereg v1.0 Section 6; amendment v1.1 A3, A4, A4b, A8).

Modes
  pilot      Group B patients only (k=1, 6 h; never primary). Exploratory check against Edward's
             pilot. Writes per-window scores for score_primary.py.
  rehearsal  Amendment A4b nested w selection at k=3, 6 h. Scores primary-43 test windows, so it
             refuses to run unless --prereg-tag names an existing git tag, and writes ONLY the
             sealed rehearsal table for select_w.py (never prints gains).

Rules implemented
  generic    all seizure + 10:1 background windows of the training-fold patients
             (background_subsample/), class-balanced weights summing to 1; optional strict
             test-period filter (A8 / W2-1) and montage categorical feature (A4)
  patient    all P_k windows: background up to the end of the run holding seizure k, plus the
             windows of exactly the first k seizures; seizures after the k-th inside P_k masked
             with a 60 s margin (windows overlapping [onset-60, end+60] removed, within the run)
  weights    patient total = w (generic total = 1); half to seizure windows (each of the k
             seizures gets an equal share, split equally over its windows), half to background
  variants   personalized | background_only (same background, same w/2 background weight,
             no seizures) | other_patient (own background + donor's first k seizures, same
             seizure weight)
  test       windows of T_k from features/: abs start >= frozen test start (periods_k.csv)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

FEATS = ["ch1_logpow_delta", "ch1_logpow_theta", "ch1_logpow_alpha", "ch1_logpow_beta", "ch1_linelen",
         "ch1_var", "ch1_spec_entropy", "ch2_logpow_delta", "ch2_logpow_theta", "ch2_logpow_alpha",
         "ch2_logpow_beta", "ch2_linelen", "ch2_var", "ch2_spec_entropy", "xcorr"]
MONTAGES = ["left", "right", "generalized"]
WIN = 2.0
MASK_MARGIN = 60.0
LGB_PARAMS = dict(n_estimators=350, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                  colsample_bytree=0.9, random_state=0, n_jobs=4, verbosity=-1)
W_GRID = (1, 5, 10, 20)


class Data:
    def __init__(self, features: list[Path], background: Path, splits: Path, recordings: Path, seizures: Path):
        self.feat_dirs, self.bg_dir = features, background
        self.folds = pd.read_csv(splits / "folds.csv")
        self.fold_of = dict(zip(self.folds.patient_id, self.folds.fold.astype(int)))
        self.periods = pd.read_csv(splits / "periods_k.csv")
        self.periods["eligible"] = self.periods.eligible.astype(str).str.lower() == "true"
        rec = pd.read_csv(recordings).sort_values(["patient_id", "run"])
        rec["run_start_s"] = rec.groupby("patient_id").duration_s.cumsum() - rec.duration_s
        self.rec = rec
        self.montage = rec.groupby("patient_id").montage.first().to_dict()
        sz = pd.read_csv(seizures).sort_values(["patient_id", "run", "onset_s"])
        sz["seizure_no"] = sz.groupby("patient_id").cumcount() + 1
        self.sz = sz
        el = self.periods[self.periods.eligible]
        self.first_test_s = (el.groupby("patient_id").test_start_h.min() * 3600).to_dict()

    def period(self, pid: str, k: int, gap: int) -> pd.Series:
        r = self.periods[(self.periods.patient_id == pid) & (self.periods.k == k) & (self.periods.gap_h == gap)]
        assert len(r) == 1 and bool(r.eligible.iloc[0]), f"{pid} not eligible at k={k}, gap={gap}"
        return r.iloc[0]

    def _file(self, pid: str) -> Path:
        for d in self.feat_dirs:
            if (d / f"{pid}.parquet").exists():
                return d / f"{pid}.parquet"
        raise FileNotFoundError(pid)

    def _abs(self, df: pd.DataFrame, pid: str) -> np.ndarray:
        rs = self.rec[self.rec.patient_id == pid].set_index("run").run_start_s
        return df.run.map(rs).to_numpy() + df.start_s.to_numpy()

    def features(self, pid: str) -> pd.DataFrame:
        df = pd.read_parquet(self._file(pid), columns=["run", "start_s", "label", *FEATS])
        df["abs_s"] = self._abs(df, pid)
        return df

    def background_subsample(self, pid: str) -> pd.DataFrame:
        df = pd.read_parquet(self.bg_dir / f"{pid}.parquet", columns=["run", "start_s", "label", *FEATS])
        df["abs_s"] = self._abs(df, pid)
        return df


def matrix(df: pd.DataFrame, montage: str | None, use_montage: bool) -> pd.DataFrame:
    x = df[FEATS].astype(np.float32).replace([np.inf, -np.inf], np.nan)
    if use_montage:
        x["montage"] = pd.Categorical([montage] * len(df), categories=MONTAGES)
    return x


def balanced(y: np.ndarray, total: float) -> np.ndarray:
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    assert n1 and n0, "need both classes"
    return np.where(y == 1, total / (2 * n1), total / (2 * n0))


def fit(x: pd.DataFrame, y: np.ndarray, wt: np.ndarray):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(**LGB_PARAMS)
    m.fit(x, y, sample_weight=wt)
    return m


class Generic:
    """Generic training set for a set of excluded folds (cached per patient)."""

    def __init__(self, data: Data, strict: bool, use_montage: bool):
        self.d, self.strict, self.use_montage = data, strict, use_montage
        self._cache: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
        self.ids: dict[str, pd.DataFrame] = {}

    def patient_rows(self, pid: str):
        if pid not in self._cache:
            b = self.d.background_subsample(pid)
            if self.strict and pid in self.d.first_test_s:
                b = b[b.abs_s + WIN <= self.d.first_test_s[pid] + 1e-6]
            # Montage belongs to the recording, not the patient (BIDS). sub-069 and sub-070 switch
            # from right to left in their last run; they enter generic training only.
            # Fix proposed by Edward (Q10_RUNWISE_MONTAGE_PATCH_V2).
            x = b[FEATS].astype(np.float32).replace([np.inf, -np.inf], np.nan)
            if self.use_montage:
                lookup = self.d.rec[self.d.rec.patient_id == pid].set_index("run").montage
                values = b.run.map(lookup)
                if values.isna().any() or not values.isin(MONTAGES).all():
                    raise ValueError(f"{pid}: missing or unknown recording montage")
                x["montage"] = pd.Categorical(values.to_numpy(), categories=MONTAGES)
            self._cache[pid] = (x.reset_index(drop=True), b.label.to_numpy())
            self.ids[pid] = b[["run", "start_s", "label"]].reset_index(drop=True)
        return self._cache[pid]

    def training(self, train_patients: list[str]):
        xs, ys = zip(*(self.patient_rows(p) for p in train_patients))
        x = pd.concat(xs, ignore_index=True)
        y = np.concatenate(ys)
        return x, y, balanced(y, 1.0)


OVERLAP_RULE = "earliest"  # amendment v1.1 A3c; set from --overlap-rule


def seizure_windows(df: pd.DataFrame, sz: pd.DataFrame) -> list[np.ndarray]:
    """Boolean mask per seizure: label-1 windows fully inside that seizure.

    Annotated seizures can overlap (sub-055 seizures 1-5). A window inside two seizures is
    handled by OVERLAP_RULE: "error" refuses (no approved rule yet); "earliest" assigns it to
    the earlier-onset seizure only, so no window is used twice.
    """
    out = []
    taken = np.zeros(len(df), bool)
    for z in sz.sort_values(["run", "onset_s"]).itertuples():
        m = ((df.run == z.run) & (df.start_s >= z.onset_s - 1e-9)
             & (df.start_s + WIN <= z.onset_s + z.duration_s + 1e-9) & (df.label == 1)).to_numpy()
        if (m & taken).any():
            if OVERLAP_RULE == "error":
                raise SystemExit(f"overlapping seizure annotations share windows (run {z.run}, onset "
                                 f"{z.onset_s}); choose --overlap-rule (amendment A3c)")
            m = m & ~taken
        taken |= m
        out.append(m)
    return out


def assert_montage(d: Data, pid: str, runs, expected: str, what: str) -> None:
    """Patient/test/donor windows are labelled with one montage; check every run used has it."""
    rec = d.rec[(d.rec.patient_id == pid) & d.rec.run.isin({int(r) for r in runs})]
    got = set(rec.montage)
    assert got == {expected}, f"{pid}: {what} runs have montage {sorted(got)}, expected {expected}"


def patient_data(d: Data, pid: str, k: int, per: pd.Series, feats: pd.DataFrame | None = None):
    """(background frame, list of k seizure frames) for P_k, with masking applied."""
    f = d.features(pid) if feats is None else feats
    f = f[f.run <= int(per.pers_last_run)]
    assert_montage(d, pid, f.run, d.montage[pid], "personalization")
    s = d.sz[(d.sz.patient_id == pid) & (d.sz.run <= int(per.pers_last_run))]
    keep = np.ones(len(f), bool)
    for z in s[s.seizure_no > k].itertuples():  # masked seizures + margin, within the run
        keep &= ~((f.run == z.run) & (f.start_s < z.onset_s + z.duration_s + MASK_MARGIN)
                  & (f.start_s + WIN > z.onset_s - MASK_MARGIN)).to_numpy()
    first = s[s.seizure_no <= k]
    assert len(first) == k, f"{pid}: fewer than {k} seizures in P_k"
    masks = seizure_windows(f, first)
    bg = f[keep & (f.label == 0).to_numpy()]
    seiz = [f[keep & m] for m in masks]
    assert all(len(x) for x in seiz), f"{pid}: a personalization seizure has no windows"
    return bg, seiz


def donor_seizures(d: Data, donor: str, k: int, recipient_montage: str | None = None) -> list[pd.DataFrame]:
    """The donor's first k seizures that have usable windows (prereg.md §13, 2026-11-09).

    A seizure whose windows were all removed by QC is skipped (only sub-122 seizure 3 in the
    dataset), so the control still carries k seizures.
    """
    f = d.features(donor)
    s = d.sz[d.sz.patient_id == donor].sort_values(["run", "onset_s"])
    masks = seizure_windows(f, s)
    used = [i for i, m in enumerate(masks) if m.any()][:k]
    assert len(used) == k, f"donor {donor}: fewer than {k} seizures with usable windows"
    if recipient_montage is not None:  # donated seizures are labelled with the recipient's montage
        assert_montage(d, donor, s.iloc[used].run, recipient_montage, "donated seizure")
    return [f[masks[i]] for i in used]


def patient_set(bg: pd.DataFrame, seiz: list[pd.DataFrame], w: float, montage: str, use_montage: bool):
    parts, ys, wts = [bg], [np.zeros(len(bg), int)], [np.full(len(bg), (w / 2) / len(bg))]
    for sw in seiz:  # each seizure gets an equal share of the seizure half
        parts.append(sw)
        ys.append(np.ones(len(sw), int))
        wts.append(np.full(len(sw), (w / 2) / len(seiz) / len(sw)))
    df = pd.concat(parts, ignore_index=True)
    return matrix(df, montage, use_montage), np.concatenate(ys), np.concatenate(wts)


def test_windows(d: Data, pid: str, per: pd.Series, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    f = d.features(pid) if feats is None else feats
    t = f[f.abs_s >= per.test_start_h * 3600 - 1e-6]
    t = t[t.abs_s + WIN <= per.test_end_h * 3600 + 1e-6]
    assert t.label.nunique() == 2, f"{pid}: test period lacks both classes"
    assert_montage(d, pid, t.run, d.montage[pid], "test")
    return t


def personalized_model(gx, gy, gw, px, py, pw):
    return fit(pd.concat([gx, px], ignore_index=True), np.concatenate([gy, py]), np.concatenate([gw, pw]))


def auroc(y, s):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from score_primary import auroc as _a
    return _a(y, s)


def primary_ids(d: Data) -> set[str]:
    p = d.periods
    return set(p[(p.k == 3) & (p.gap_h == 6) & p.eligible].patient_id)


def run_pilot(d: Data, args) -> None:
    """Group B at k=1, 6 h. Generic: per fold (protocol) or Group A only (Edward's pilot setup)."""
    p = d.periods
    k1 = set(p[(p.k == 1) & (p.gap_h == 6) & p.eligible].patient_id)
    group_b = sorted(k1 - primary_ids(d))
    ever = set(p[p.eligible].patient_id)
    group_a = sorted(set(d.fold_of) - ever)
    assert len(group_b) == 29 and not (set(group_b) & primary_ids(d))
    gen = Generic(d, args.strict, args.montage)
    models = {}
    rows = []
    for i, pid in enumerate(group_b, 1):
        t0 = time.time()
        if args.generic == "group_a":
            key = "A"
            train = group_a
        else:
            key = d.fold_of[pid]
            train = [q for q, f in d.fold_of.items() if f != key]
        if key not in models:
            models[key] = gen.training(train)
            models[key] = (*models[key], fit(*models[key]))
        gx, gy, gw, gm = models[key]
        per = d.period(pid, 1, 6)
        feats = d.features(pid)
        bg, seiz = patient_data(d, pid, 1, per, feats)
        t = test_windows(d, pid, per, feats)
        tx = matrix(t, d.montage[pid], args.montage)
        out = t[["run", "start_s", "label"]].assign(patient_id=pid, generic=gm.predict_proba(tx)[:, 1])
        for w in args.w:
            px, py, pw = patient_set(bg, seiz, w, d.montage[pid], args.montage)
            out[f"k1_w{w:g}"] = personalized_model(gx, gy, gw, px, py, pw).predict_proba(tx)[:, 1]
            if args.background_only:
                bgx = matrix(bg, d.montage[pid], args.montage)
                bgw = np.full(len(bg), (w / 2) / len(bg))
                m = fit(pd.concat([gx, bgx], ignore_index=True), np.concatenate([gy, np.zeros(len(bg), int)]),
                        np.concatenate([gw, bgw]))
                out[f"background_only_w{w:g}"] = m.predict_proba(tx)[:, 1]
        rows.append(out)
        print(f"[{i}/29] {pid}: {len(t):,} test windows, {time.time() - t0:.0f}s", flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(res):,} rows)")


def run_rehearsal(d: Data, args) -> None:
    r = subprocess.run(["git", "rev-parse", f"{args.prereg_tag}^{{commit}}"], capture_output=True, text=True)
    if not args.prereg_tag or r.returncode != 0:
        raise SystemExit("rehearsal scores primary-43 test windows: requires --prereg-tag <existing frozen tag>")
    eligible = sorted(primary_ids(d))
    gen = Generic(d, args.strict, args.montage)
    folds = sorted(set(d.fold_of.values()))
    nested = {}
    rows = []
    cache = {}
    for f in folds:
        for pid in [q for q in eligible if d.fold_of[q] != f]:
            g = d.fold_of[pid]
            key = frozenset({f, g})
            if key not in nested:
                train = [q for q, ff in d.fold_of.items() if ff not in key]
                gx, gy, gw = gen.training(train)
                nested[key] = (gx, gy, gw, fit(gx, gy, gw))
            gx, gy, gw, gm = nested[key]
            if pid not in cache:
                per = d.period(pid, 3, 6)
                feats = d.features(pid)
                bg, seiz = patient_data(d, pid, 3, per, feats)
                t = test_windows(d, pid, per, feats)
                cache[pid] = (bg, seiz, t, matrix(t, d.montage[pid], args.montage))
            bg, seiz, t, tx = cache[pid]
            a_gen = auroc(t.label.to_numpy(), gm.predict_proba(tx)[:, 1])
            for w in W_GRID:
                px, py, pw = patient_set(bg, seiz, w, d.montage[pid], args.montage)
                a_p = auroc(t.label.to_numpy(), personalized_model(gx, gy, gw, px, py, pw).predict_proba(tx)[:, 1])
                rows.append((f, pid, g, w, f"{f};{g}", a_gen, a_p))
            print(f"outer fold {f}: rehearsed {pid}", flush=True)  # no scores printed
    out = pd.DataFrame(rows, columns=["outer_fold", "patient_id", "patient_fold", "w", "generic_excluded_folds",
                                      "auroc_generic", "auroc_personalized"])
    out.to_csv(args.out, index=False)
    print(f"wrote sealed rehearsal table {args.out}; run select_w.py WITHOUT --unseal")


def check_tag(tag: str | None) -> str:
    r = subprocess.run(["git", "rev-parse", f"{tag}^{{commit}}"], capture_output=True, text=True)
    if not tag or r.returncode != 0:
        raise SystemExit("primary-43 patients requested: requires --prereg-tag <existing frozen tag>")
    return r.stdout.strip()


def run_score(d: Data, args) -> None:
    """Per-window scores for one (k, gap, test-window k) configuration, every variant.

    Personalization uses P_k; test windows are the native T_{test_k} (test_k = k for the native
    analyses; test_k = 5 for the same-patient k-curve on the common k=5 windows).
    """
    k, gap, tk = args.k, args.gap, args.test_k or args.k
    p = d.periods

    def el(kk):
        return set(p[(p.k == kk) & (p.gap_h == gap) & p.eligible].patient_id)

    cohort = sorted(el(k) & el(tk))
    prim = primary_ids(d)
    if args.patients == "pilot":
        cohort = [q for q in cohort if q not in prim]
        if not cohort:
            raise SystemExit("no non-primary patients eligible for this configuration")
    tag_commit = check_tag(args.prereg_tag) if set(cohort) & prim else None
    if args.w_selection:
        w_by_fold = {int(f): float(w) for f, w in json.loads(args.w_selection.read_text())["w_by_fold"].items()}
    elif args.w and len(args.w) == 1:
        w_by_fold = {f: args.w[0] for f in set(d.fold_of.values())}
    else:
        raise SystemExit("give --w-selection or exactly one --w")
    donors = pd.read_csv(args.splits / "donors.csv", keep_default_na=False)
    donors = donors[donors.k == k].set_index(["patient_id", "seed"]).donor_id.to_dict()
    gen = Generic(d, args.strict, args.montage)
    models = {}
    rows, pk_rows, t_start = [], [], time.time()
    for i, pid in enumerate(cohort, 1):
        f = d.fold_of[pid]
        if f not in models:
            train = [q for q, ff in d.fold_of.items() if ff != f]
            gx, gy, gw = gen.training(train)
            models[f] = (gx, gy, gw, fit(gx, gy, gw), train)
        gx, gy, gw, gm, _ = models[f]
        w = w_by_fold[f]
        feats = d.features(pid)
        per_k, per_t = d.period(pid, k, gap), d.period(pid, tk, gap)
        assert per_t.test_start_h + 1e-9 >= per_k.test_start_h, "test windows start before T_k"
        bg, seiz = patient_data(d, pid, k, per_k, feats)
        t = test_windows(d, pid, per_t, feats)
        tx = matrix(t, d.montage[pid], args.montage)
        bx = matrix(bg, d.montage[pid], args.montage)
        out = t[["run", "start_s", "label"]].assign(patient_id=pid, generic=gm.predict_proba(tx)[:, 1])
        # P_k background scores (amendment A7 cut-off data): the same fitted models applied to the
        # patient's personalization-period background windows (masked and QC windows excluded).
        pk = (bg[["run", "start_s", "label"]].assign(patient_id=pid, generic=gm.predict_proba(bx)[:, 1])
              if args.pk_out else None)

        def score(name, model):
            out[name] = model.predict_proba(tx)[:, 1]
            if pk is not None:
                pk[name] = model.predict_proba(bx)[:, 1]

        if "personalized" in args.variants:
            px, py, pw = patient_set(bg, seiz, w, d.montage[pid], args.montage)
            score("personalized", personalized_model(gx, gy, gw, px, py, pw))
        if "background_only" in args.variants:
            m = fit(pd.concat([gx, bx], ignore_index=True), np.concatenate([gy, np.zeros(len(bg), int)]),
                    np.concatenate([gw, np.full(len(bg), (w / 2) / len(bg))]))
            score("background_only", m)
        if "other_patient" in args.variants:
            for seed in (0, 1):
                donor = donors[(pid, seed)]
                assert donor and d.fold_of[donor] != f and d.montage[donor] == d.montage[pid], (pid, seed, donor)
                px, py, pw = patient_set(bg, donor_seizures(d, donor, k, d.montage[pid]), w, d.montage[pid], args.montage)
                score(f"other_patient_s{seed}", personalized_model(gx, gy, gw, px, py, pw))
        rows.append(out)
        if pk is not None:
            assert (pk.label == 0).all() and pk.run.max() <= int(per_k.pers_last_run), "P_k scores must be P_k background"
            pk_rows.append(pk)
        print(f"[{i}/{len(cohort)}] {pid}: {len(t):,} test windows ({time.time() - t_start:.0f}s elapsed)", flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(args.out, index=False)
    stem = args.out.name.split(".")[0]
    consumed = pd.concat([gen.ids[q].assign(fold=f, patient_id=q) for f, (*_, train) in models.items()
                          for q in train], ignore_index=True)
    cpath = args.out.with_name(stem + "_generic_consumed.csv.gz")
    consumed.to_csv(cpath, index=False)
    meta = {"k": k, "gap_h": gap, "test_k": tk, "patients": cohort, "n_patients": len(cohort),
            "variants": args.variants, "w_by_fold": w_by_fold, "strict": args.strict, "montage": args.montage,
            "overlap_rule": OVERLAP_RULE, "prereg_tag": args.prereg_tag, "prereg_tag_commit": tag_commit,
            "lgb_params": LGB_PARAMS, "mask_margin_s": MASK_MARGIN, "scores": str(args.out),
            "generic_consumed": str(cpath)}
    if args.pk_out:
        pk_all = pd.concat(pk_rows, ignore_index=True)
        pk_all.to_parquet(args.pk_out, index=False)
        meta["pk_scores"] = str(args.pk_out)
        meta["pk_rows"] = int(len(pk_all))
        print(f"wrote {args.pk_out} ({len(pk_all):,} P_k background rows)")
    args.out.with_name(stem + "_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out} ({len(res):,} rows), {cpath.name}, meta")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "rehearsal", "score"])
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--seizures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--strict", action="store_true", help="drop all patients' test-period windows from generic training (W2-1)")
    ap.add_argument("--montage", action="store_true", help="add montage categorical feature (A4)")
    ap.add_argument("--generic", choices=["fold", "group_a"], default="fold", help="pilot mode only")
    ap.add_argument("--w", type=float, nargs="+", default=[1.0], help="pilot mode only")
    ap.add_argument("--background-only", action="store_true", help="pilot mode only")
    ap.add_argument("--prereg-tag")
    ap.add_argument("--k", type=int, help="score mode: personalization k")
    ap.add_argument("--gap", type=int, default=6, help="score mode: gap in recorded hours")
    ap.add_argument("--test-k", type=int, help="score mode: k whose native test windows are scored (5 = common k-curve)")
    ap.add_argument("--patients", choices=["pilot", "all"], default="pilot",
                    help="score mode: pilot = non-primary only; all = every eligible patient (needs --prereg-tag)")
    ap.add_argument("--variants", nargs="+", default=["personalized", "background_only", "other_patient"],
                    choices=["personalized", "background_only", "other_patient"])
    ap.add_argument("--w-selection", type=Path, help="score mode: w_selection.json from select_w.py")
    ap.add_argument("--pk-out", type=Path, help="score mode: also write P_k background scores (A7 cut-off data) to this .parquet")
    ap.add_argument("--overlap-rule", choices=["error", "earliest"], default="earliest",
                    help="windows inside two overlapping seizure annotations (amendment A3c)")
    a = ap.parse_args()
    global OVERLAP_RULE
    OVERLAP_RULE = a.overlap_rule
    d = Data(a.features, a.background, a.splits, a.recordings, a.seizures)
    {"pilot": run_pilot, "rehearsal": run_rehearsal, "score": run_score}[a.mode](d, a)


if __name__ == "__main__":
    main()
