"""Personalize the strongest model (CBraMod probe) under frozen prereg v1.1.

  simulate  For each test fold, rehearse every (lr, epochs) setting on eligible patients from the
            other folds, using nested generic probes that exclude both folds (docs/decisions.md W2-3).
            w is not searched: each fold uses its A4b w from the team's sealed selection (W2-12).
            Picks one setting per test fold: the highest mean AUROC gain over rehearsal patients,
            ties to the smaller lr, then fewer epochs (prereg.md section 13).
            Output is sealed as in amendment A4b: only the chosen settings and the table's SHA-256
            are shown; nobody opens rehearsal_sealed.csv until primary scoring is complete.
  run       For each eligible patient at one configuration (--k, --gap, --test-k), build generic,
            personalized, background-only and two other-patient variants with their fold's chosen
            setting; save test-window scores and the fitted probes.
  merge     Combine finished runs: scores_<config>.parquet per configuration, the input of
            seizeit2_personalization/code/score_primary.py, and scores_variants.parquet with all of them.

Arguments of simulate and run:
  --emb-sub DIR   embeddings of the fixed 10:1 subsample, all patients (generic training, donors)
  --emb-all DIR   embeddings of every window of the patients being personalized
  --splits DIR    splits_exact/ (folds.csv, periods_k.csv, donors.csv)
  --generic DIR   from scripts/train_generic_strong.py --nested
  --out DIR       outside the repository: scores are never committed (prereg section 2)
  --patients pilot   eligible patients outside the primary 43 (default); no tag needed
  --patients all     needs --freeze-tag prereg-v1.1 and --gates-cleared (amendment A15)
  --w-selection FILE simulate only: the team's sealed A4b w per fold
                     (default seizeit2_personalization/validation/w_selection_v1.1.json)

  --only ID ...      simulate and run: process only these patients of the cohort (the patient-by-patient
                     loop, scripts/stream_all_windows.py); the cohort itself, and so cohort.json, is
                     unchanged, and simulate then only appends rows: settings are picked by a final
                     simulate without --only, once every rehearsal patient is done.

Checkpointing: simulate appends each result to a CSV and skips rows already there; run writes one
scores file per patient and skips patients already done; merge refuses an unfinished configuration.
"""
import argparse
import csv
import hashlib
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import personalize as PZ  # noqa: E402
import probe as P  # noqa: E402
from annotations import load_runs, load_seizures  # noqa: E402
from train_generic_strong import load_patient, norm_id  # noqa: E402

LRS, EPOCHS = (1e-4, 1e-3, 1e-2), (1, 5)  # approved by Sindhya 2026-11-10, prereg.md section 13 (W2-12)
W_SELECTION = REPO / "seizeit2_personalization" / "validation" / "w_selection_v1.1.json"
PRIMARY_K, PRIMARY_GAP_H = 3, 6
FREEZE_TAG = "prereg-v1.1"


class Study:
    """Everything shared by simulate and run: annotations, frozen splits and embeddings."""

    def __init__(self, args):
        self.args = args
        self.runs = load_runs()
        self.sz = load_seizures(self.runs)
        folds = pd.read_csv(args.splits / "folds.csv", dtype=str)
        self.fold_of = dict(zip(folds["patient_id"].map(norm_id), folds["fold"].astype(int)))
        per = pd.read_csv(args.splits / "periods_k.csv")
        per = per[per["eligible"].astype(str).str.lower() == "true"]
        self.frozen = {(norm_id(r["patient_id"]), int(r["k"]), int(r["gap_h"])): r for r in per.to_dict("records")}
        don = pd.read_csv(args.splits / "donors.csv", dtype=str, keep_default_na=False)
        self.donors = {(norm_id(r.patient_id), int(r.k), int(r.seed)): norm_id(r.donor_id)
                       for r in don[don["donor_id"] != ""].itertuples()}
        self.primary = self.eligible(PRIMARY_K, PRIMARY_GAP_H)
        # A8: per-patient rule. Kept as stored (float16, exact); cast to float32 when the generic set is built.
        self.sub = {p: load_patient(args.emb_sub, p, self.runs, None, dtype=np.float16) for p in self.fold_of}
        self._generic = (None, None)
        self._patient = (None, None)

    def eligible(self, k: int, gap: int) -> set[str]:
        return {p for p, kk, g in self.frozen if kk == k and g == gap}

    def cohort(self, k: int, gap: int, test_k: int) -> list[str]:
        patients = self.eligible(k, gap) & self.eligible(test_k, gap)
        return sorted(patients - self.primary if self.args.patients == "pilot" else patients)

    def generic_data(self, exclude: set[int]):
        """Generic training set without the excluded folds; the latest one stays in memory."""
        if self._generic[0] != exclude:
            self._generic = (None, None)  # free the previous set before building the next
            patients = sorted(p for p, f in self.fold_of.items() if f not in exclude)
            X = np.concatenate([self.sub[p][0] for p in patients], dtype=np.float32)
            y = np.concatenate([self.sub[p][1] for p in patients])
            self._generic = (exclude, (X, y, PZ.balanced_weights(y)))
        return self._generic[1]

    @staticmethod
    def todo(cohort: list[str], args) -> list[str]:
        """The part of the cohort this call processes (--only); the cohort itself stays whole."""
        only = getattr(args, "only", None)
        return [p for p in cohort if p in {norm_id(q) for q in only}] if only else cohort

    def patient(self, p: str):
        """One patient's all-window embeddings, as stored (float16: exact, half the RAM of float32).

        The latest patient stays in memory (simulate needs it once per fold); release_patient() frees it.
        """
        if self._patient[0] != p:
            self._patient = (None, None)  # free the previous patient before loading the next
            path = self.args.emb_all / f"sub-{p}.npz"
            if not path.exists():
                sys.exit(f"{path} not found: all-window embeddings are needed for every patient still to process.")
            d = np.load(path)
            runs = self.runs[self.runs.patient == p]
            self._patient = (p, (d["emb"], d["label"].astype(int), PZ.absolute_start(d["run"], d["start_s"], runs),
                                 d["run"], d["start_s"]))
        return self._patient[1]

    def release_patient(self) -> None:
        self._patient = (None, None)

    def periods(self, p: str, k: int, gap: int):
        return PZ.periods(self.frozen[(p, k, gap)], self.runs[self.runs.patient == p], self.sz[self.sz.patient == p])

    def donor_seizures(self, donor: str, k: int):
        """The donor's first k seizures that have usable windows (prereg.md section 13, 2026-11-09).

        A seizure whose windows were all removed by QC is skipped (in the dataset only sub-122
        seizure 3, so sub-122 donates seizures 1, 2 and 4 at k=3): the control keeps k seizures.
        Returns the windows and their seizure number 0..k-1 among the donated seizures.
        """
        d = np.load(self.args.emb_sub / f"sub-{donor}.npz")
        runs, sz = self.runs[self.runs.patient == donor], self.sz[self.sz.patient == donor]
        abs_s = PZ.absolute_start(d["run"], d["start_s"], runs)
        ids = PZ.seizure_ids(abs_s, d["label"].astype(int), sz.sort_values("abs_onset_s"))
        used = [j for j in range(len(sz)) if (ids == j).any()][:k]
        if len(used) < k:
            sys.exit(f"donor sub-{donor}: only {len(used)} seizures with usable windows, {k} needed")
        keep = np.isin(ids, used)
        return d["emb"][keep].astype(np.float32), np.searchsorted(used, ids[keep])


def require_allowed(args) -> None:
    """The primary 43 need the frozen tag and the cleared gates; pilot patients need neither."""
    if args.patients == "pilot":
        return
    if args.freeze_tag != FREEZE_TAG:
        sys.exit(f"--freeze-tag {FREEZE_TAG} is required: primary patients are scored only under the frozen protocol.")
    found = subprocess.run(["git", "-C", str(REPO), "rev-parse", "-q", "--verify", f"refs/tags/{args.freeze_tag}"],
                           capture_output=True).returncode == 0
    if not found:
        sys.exit(f"git tag {args.freeze_tag!r} not found: run git fetch --tags.")
    if not args.gates_cleared:
        sys.exit("Amendment A15: primary scoring waits for the pre-scoring gates, even after the tag. "
                 "Pass --gates-cleared only once the team confirms they are resolved.")


def tune_variant(probe, generic, X_p, y_p, w_p, lr, epochs):
    return PZ.fine_tune(probe, *generic, X_p, y_p, w_p, lr, epochs)


def personalized_probe(probe, generic, X, label, abs_s, per, setting):
    lr, epochs, w = setting
    bg, seiz, ids = PZ.select_windows(abs_s, label, per)
    bg_w, sz_w = PZ.patient_weights(int(bg.sum()), ids[seiz], w, generic[2].sum())
    X_p = X[np.r_[np.flatnonzero(bg), np.flatnonzero(seiz)]]  # background then seizure windows, one copy
    y_p = np.r_[np.zeros(bg.sum()), np.ones(seiz.sum())]
    w_p = np.r_[np.full(bg.sum(), bg_w), sz_w]
    return tune_variant(probe, generic, X_p, y_p, w_p, lr, epochs)


def code_commit() -> str:
    """HEAD, marked -dirty when tracked files differ from it (results then do not follow from the commit)."""
    git = ["git", "-C", str(REPO)]
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(git + ["status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def auroc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def simulate(study: Study, args) -> None:
    if not args.w_selection.exists():
        sys.exit(f"{args.w_selection} not found: sync with the team's main branch (A4b w selection).")
    w_sel = json.loads(args.w_selection.read_text())
    if not w_sel.get("sealed"):
        sys.exit("The w selection must be the sealed A4b selection.")
    w_of = {int(f): float(w) for f, w in w_sel["w_by_fold"].items()}
    if args.patients == "all" and (args.k, args.gap) != (PRIMARY_K, PRIMARY_GAP_H):
        sys.exit("The rehearsal on the analysis patients is fixed at k=3, 6 h (amendment A4b).")
    rows_path, picks_path = args.out / "rehearsal_sealed.csv", args.out / "personalization_settings.json"
    # (fold, patient) pairs whose rehearsal test period lacks one class: no rows, recorded so that
    # a later call skips them without reloading the patient (holds no gains, not sealed)
    skip_path = args.out / "rehearsal_skipped.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path, dtype={"patient": str})
        done = set(zip(prev.test_fold, prev.patient, prev.lr, prev.epochs, prev.w))
    skipped = set()
    if skip_path.exists():
        prev = pd.read_csv(skip_path, dtype={"patient": str})
        skipped = set(zip(prev.test_fold, prev.patient))
    cohort = study.cohort(args.k, args.gap, args.k)
    todo = set(study.todo(cohort, args))
    grid = list(itertools.product(LRS, EPOCHS))
    new = not rows_path.exists()
    with open(rows_path, "a", newline="") as fh:
        out = csv.writer(fh)
        if new:
            out.writerow(["test_fold", "patient", "lr", "epochs", "w", "generic_auroc", "auroc", "gain", "seconds"])
        for f in sorted(set(study.fold_of.values())):
            w = w_of[f]
            for p in sorted((q for q in cohort if study.fold_of[q] != f), key=lambda q: study.fold_of[q]):
                if p not in todo or (f, p) in skipped or all((f, p, lr, e, w) in done for lr, e in grid):
                    continue
                g = study.fold_of[p]
                a, b = sorted((f, g))
                probe = P.load(args.generic / "nested" / f"excl{a}_{b}.json")
                per = study.periods(p, args.k, args.gap)
                X, label, abs_s, *_ = study.patient(p)
                test = PZ.test_windows(abs_s, per)
                X_test = X[test]  # one copy, scored by every setting
                base = auroc(label[test], P.score(probe, X_test))
                if base is None:
                    new_skip = not skip_path.exists()
                    with open(skip_path, "a", newline="") as sk:
                        csv.writer(sk).writerows(([["test_fold", "patient"]] if new_skip else []) + [[f, p]])
                    continue
                generic = study.generic_data({f, g})
                assert p not in {q for q, h in study.fold_of.items() if h not in {f, g}}, "rehearsal patient in generic data"
                for lr, epochs in grid:
                    if (f, p, lr, epochs, w) in done:
                        continue
                    t0 = time.time()
                    tuned = personalized_probe(probe, generic, X, label, abs_s, per, (lr, epochs, w))
                    a_p = auroc(label[test], P.score(tuned, X_test))
                    out.writerow([f, p, lr, epochs, w, base, a_p, a_p - base, round(time.time() - t0, 1)])
                    fh.flush()
    if getattr(args, "only", None):
        return  # rows only; the final simulate without --only picks the settings
    rows = pd.read_csv(rows_path, dtype={"patient": str})
    picks = {}
    for f, r in rows.groupby("test_fold"):
        mean = r.groupby(["lr", "epochs", "w"])["gain"].mean().round(12).reset_index()
        # one w per fold (A4b); ties go to the smaller lr, then fewer epochs (prereg.md section 13)
        best = mean.sort_values(["gain", "lr", "epochs"], ascending=[False, True, True]).iloc[0]
        picks[int(f)] = {"lr": float(best.lr), "epochs": int(best.epochs), "w": float(best.w),
                         "n_rehearsal_patients": int(r.patient.nunique())}
    sealed = {"k": args.k, "gap_h": args.gap, "grid": {"lr": LRS, "epochs": EPOCHS}, "w_selection_sha256": w_sel["rehearsal_sha256"], "folds": picks,
              "rehearsal_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest()}
    picks_path.write_text(json.dumps(sealed, indent=2))
    print(json.dumps(sealed, indent=2))  # settings and hash only: gains stay sealed (A4b)


def run(study: Study, args) -> None:
    settings = json.loads((args.out / "personalization_settings.json").read_text())
    k, gap, test_k = args.k, args.gap, args.test_k or args.k
    name = f"k{k}_g{gap}_t{test_k}"
    scores_dir, probes_dir = args.out / "scores" / name, args.out / "probes" / name
    scores_dir.mkdir(parents=True, exist_ok=True)
    probes_dir.mkdir(parents=True, exist_ok=True)
    cohort = study.cohort(k, gap, test_k)
    meta = {"k": k, "gap_h": gap, "test_k": test_k, "patients": cohort, "settings": settings, "freeze_tag": args.freeze_tag,
            "commit": code_commit()}
    meta_path = scores_dir / "cohort.json"
    if meta_path.exists() and (old := json.loads(meta_path.read_text())) != meta:
        changed = ", ".join(key for key in meta if old.get(key) != meta[key])
        sys.exit(f"{scores_dir}: started under a different {changed}; its score files would mix two setups. "
                 "Use a new --out folder.")
    meta_path.write_text(json.dumps(meta, indent=2))
    for p in study.todo(cohort, args):
        dest = scores_dir / f"sub-{p}.parquet"
        if dest.exists():
            continue
        f = study.fold_of[p]
        s = settings["folds"][str(f)]
        setting = (s["lr"], s["epochs"], s["w"])
        probe = P.load(args.generic / f"fold{f}.json")
        generic = study.generic_data({f})
        assert p not in {q for q, h in study.fold_of.items() if h != f}, "test patient in generic data"
        X, label, abs_s, run_no, start_s = study.patient(p)
        per, per_test = study.periods(p, k, gap), study.periods(p, test_k, gap)
        assert per_test.test_start_s + 1e-3 >= per.test_start_s, "test windows start before T_k"
        keep = PZ.test_windows(abs_s, per_test)
        assert 0 < label[keep].sum() < keep.sum(), f"sub-{p}: test period lacks both classes"
        bg, seiz, ids = PZ.select_windows(abs_s, label, per)
        bg_w, _ = PZ.patient_weights(int(bg.sum()), ids[seiz], s["w"], generic[2].sum())
        fits = {"personalized": personalized_probe(probe, generic, X, label, abs_s, per, setting),
                "background_only": tune_variant(probe, generic, X[bg], np.zeros(bg.sum()), np.full(bg.sum(), bg_w), s["lr"], s["epochs"])}
        donors = {}
        for seed in (0, 1):
            donors[seed] = donor = study.donors[(p, k, seed)]
            assert study.fold_of[donor] != f, "donor from the test patient's fold"
            X_d, id_d = study.donor_seizures(donor, k)
            X_p = np.concatenate([X[bg], X_d])
            y_p = np.r_[np.zeros(bg.sum()), np.ones(len(X_d))]
            w_p = np.r_[np.full(bg.sum(), bg_w), PZ.donor_weights(id_d, s["w"], generic[2].sum())]
            fits[f"other_patient_s{seed}"] = tune_variant(probe, generic, X_p, y_p, w_p, s["lr"], s["epochs"])
        scores = pd.DataFrame({"patient_id": f"sub-{p}", "run": run_no[keep], "start_s": start_s[keep], "label": label[keep],
                               "generic": P.score(probe, X_keep := X[keep]).astype(np.float32)})
        for variant, fit in fits.items():
            scores[variant] = P.score(fit, X_keep).astype(np.float32)
        # the fitted probes let event metrics compute cut-offs on P_k later without refitting
        P.save({"setting": s, "donors": donors, "fits": {v: {"coef": fit["coef"], "intercept": fit["intercept"]} for v, fit in fits.items()}},
               probes_dir / f"sub-{p}.json")
        tmp = dest.with_suffix(".tmp")
        scores.to_parquet(tmp, index=False)
        tmp.rename(dest)
        print(f"{name} sub-{p}: {int(keep.sum())} test windows", flush=True)


def merge(args) -> None:
    writer = None
    configs = sorted(d for d in (args.out / "scores").iterdir() if d.is_dir())
    setups = {d.name: {key: json.loads((d / "cohort.json").read_text()).get(key) for key in ("settings", "freeze_tag", "commit")}
              for d in configs}
    if len({json.dumps(s, sort_keys=True) for s in setups.values()}) > 1:
        sys.exit(f"{args.out}: configurations were scored under different settings, freeze tag or code: {setups}")
    for d in configs:
        patients = json.loads((d / "cohort.json").read_text())["patients"]
        missing = [p for p in patients if not (d / f"sub-{p}.parquet").exists()]
        if missing:
            sys.exit(f"{d.name}: {len(missing)} of {len(patients)} patients unfinished, e.g. {missing[:5]}")
        scores = pd.concat([pd.read_parquet(d / f"sub-{p}.parquet") for p in patients], ignore_index=True)
        scores.to_parquet(args.out / f"scores_{d.name}.parquet", index=False)
        table = pa.Table.from_pandas(scores.assign(config=d.name), preserve_index=False)
        writer = writer or pq.ParquetWriter(args.out / "scores_variants.parquet", table.schema)
        writer.write_table(table)
        print(f"{d.name}: {len(patients)} patients, {len(scores):,} windows", flush=True)
    if writer:
        writer.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--emb-sub", type=Path, required=True)
    common.add_argument("--emb-all", type=Path, required=True)
    common.add_argument("--splits", type=Path, required=True)
    common.add_argument("--generic", type=Path, required=True)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--patients", choices=["pilot", "all"], default="pilot")
    common.add_argument("--freeze-tag")
    common.add_argument("--gates-cleared", action="store_true", help="team confirmed the amendment A15 gates")
    common.add_argument("--k", type=int, default=PRIMARY_K)
    common.add_argument("--gap", type=int, default=PRIMARY_GAP_H)
    common.add_argument("--only", nargs="+", metavar="ID", help="process only these patients of the cohort")
    sim = sub.add_parser("simulate", parents=[common])
    sim.add_argument("--w-selection", type=Path, default=W_SELECTION)
    go = sub.add_parser("run", parents=[common])
    go.add_argument("--test-k", type=int, help="test windows of T at this k (5 for the same-patient k-curve); default --k")
    sub.add_parser("merge").add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if REPO in args.out.resolve().parents:
        sys.exit("--out must be outside the repository: scores are never committed.")
    if args.command == "merge":
        return merge(args)
    require_allowed(args)
    study = Study(args)
    {"simulate": simulate, "run": run}[args.command](study, args)


if __name__ == "__main__":
    main()
