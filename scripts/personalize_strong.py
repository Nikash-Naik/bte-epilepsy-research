"""Personalize the strongest model (CBraMod probe): rehearsal to pick settings, then the real run.

  simulate  For each test fold, rehearse every setting (lr, epochs, w) on eligible patients from the
            other folds, using nested generic probes that exclude both folds (docs/decisions.md W2-3).
            Picks one setting per test fold: the highest mean AUROC gain over rehearsal patients.
  run       For each eligible patient, build generic, personalized, background-only and two
            other-patient variants at each k, using their fold's chosen setting; save test scores.

Common arguments:
  --emb-sub DIR   embeddings of the fixed 10:1 subsample, all patients (generic training, donors)
  --emb-all DIR   embeddings of every window of the patients being personalized
  --folds CSV --generic DIR (from scripts/train_generic_strong.py --nested)
  --freeze-tag T --gates-cleared  required for analysis-group patients: the tag must exist (prereg-v1.0)
                  and the team must have resolved the prereg section 14 pre-scoring gates
  --test-cohort P [P ...] --gap-h 0 --k 1  code test on patients outside every analysis group; no tag needed

Checkpointing: simulate appends each result to a CSV and skips rows already there; run writes one
scores file per patient and skips patients already done.
"""
import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import personalize as PZ  # noqa: E402
import probe as P  # noqa: E402
from annotations import load_runs, load_seizures  # noqa: E402
from eligibility import Reading, eligible_patients  # noqa: E402
from train_generic_strong import groups, load_patient, norm_id  # noqa: E402

LRS, EPOCHS = (1e-4, 1e-3, 1e-2), (1, 5)  # grid proposed, not yet team-approved (docs/decisions.md W2-8)
WEIGHTS = (1,)  # prereg v1.0 section 6 fixes w = 1
PRIMARY_K, PRIMARY_GAP_H = 3, 6


class Study:
    """Everything shared by the two commands: annotations, folds and embeddings."""

    def __init__(self, args):
        self.args = args
        self.runs = load_runs()
        self.sz = load_seizures(self.runs)
        folds = pd.read_csv(args.folds, dtype=str)
        self.fold_of = dict(zip(folds["patient_id"].map(norm_id), folds["fold"].astype(int)))
        sides = self.runs.groupby("patient")["side"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
        self.side_of = sides.to_dict()
        self.n_seizures = self.sz.groupby("patient").size().to_dict()
        first_test = groups(self.runs, self.sz)[1] if args.strict_test_periods else {}
        self.sub = {p: load_patient(args.emb_sub, p, self.runs, first_test.get(p)) for p in self.fold_of}

    def generic_data(self, exclude: set[int]):
        patients = sorted(p for p, f in self.fold_of.items() if f not in exclude)
        X = np.concatenate([self.sub[p][0] for p in patients])
        y = np.concatenate([self.sub[p][1] for p in patients])
        return X, y, PZ.balanced_weights(y)

    def patient(self, p: str):
        d = np.load(self.args.emb_all / f"sub-{p}.npz")
        runs = self.runs[self.runs.patient == p]
        return d["emb"].astype(np.float32), d["label"].astype(int), PZ.absolute_start(d["run"], d["start_s"], runs)

    def periods(self, p: str, k: int, gap_h: float):
        return PZ.periods(self.runs[self.runs.patient == p], self.sz[self.sz.patient == p], k, gap_h)

    def donor_seizures(self, donor: str, k: int):
        d = np.load(self.args.emb_sub / f"sub-{donor}.npz")
        runs, sz = self.runs[self.runs.patient == donor], self.sz[self.sz.patient == donor]
        abs_s = PZ.absolute_start(d["run"], d["start_s"], runs)
        ids = PZ.seizure_ids(abs_s, d["label"].astype(int), sz.sort_values("abs_onset_s").iloc[:k])
        return d["emb"][ids >= 0].astype(np.float32), ids[ids >= 0]


def require_allowed(args, runs, sz) -> None:
    """Scoring main patients needs the freeze tag; the code test must stay outside the analysis groups."""
    if args.test_cohort:
        groups = set(eligible_patients(runs, sz, 1, PRIMARY_GAP_H, Reading()))
        clash = groups & {norm_id(p) for p in args.test_cohort}
        if clash:
            sys.exit(f"test cohort includes analysis-group patients: {sorted(clash)}")
        return
    if not args.freeze_tag:
        sys.exit("--freeze-tag is required: main patients cannot be scored before the protocol is frozen.")
    found = subprocess.run(["git", "-C", str(REPO), "rev-parse", "-q", "--verify", f"refs/tags/{args.freeze_tag}"],
                           capture_output=True).returncode == 0
    if not found:
        sys.exit(f"git tag {args.freeze_tag!r} not found: main patients cannot be scored before the freeze.")
    if not args.gates_cleared:
        sys.exit("Prereg section 14: primary scoring waits for the pre-scoring gates and external timestamp, "
                 "even after the tag. Pass --gates-cleared only once the team confirms they are resolved.")


def tune_variant(probe, generic, X_p, y_p, w_p, lr, epochs):
    return PZ.fine_tune(probe, *generic, X_p, y_p, w_p, lr, epochs)


def personalized_probe(study, probe, generic, X, label, abs_s, per, setting):
    lr, epochs, w = setting
    bg, seiz, ids = PZ.select_windows(abs_s, label, per)
    bg_w, sz_w = PZ.patient_weights(int(bg.sum()), ids[seiz], w)
    X_p = np.concatenate([X[bg], X[seiz]])
    y_p = np.r_[np.zeros(bg.sum()), np.ones(seiz.sum())]
    w_p = np.r_[np.full(bg.sum(), bg_w), sz_w]
    return tune_variant(probe, generic, X_p, y_p, w_p, lr, epochs)


def auroc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def simulate(study: Study, args) -> None:
    rows_path, picks_path = args.out / "simulation.csv", args.out / "personalization_settings.json"
    args.out.mkdir(parents=True, exist_ok=True)
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path, dtype={"patient": str})
        done = set(zip(prev.test_fold, prev.patient, prev.lr, prev.epochs, prev.w))
    cohort = [norm_id(p) for p in args.test_cohort] if args.test_cohort else [
        p for p in eligible_patients(study.runs, study.sz, args.k, args.gap_h, Reading())]
    grid = list(itertools.product(LRS, EPOCHS, WEIGHTS))
    new = not rows_path.exists()
    with open(rows_path, "a", newline="") as fh:
        out = csv.writer(fh)
        if new:
            out.writerow(["test_fold", "patient", "lr", "epochs", "w", "generic_auroc", "auroc", "gain", "seconds"])
        for f in sorted(set(study.fold_of.values())):
            for p in [q for q in cohort if study.fold_of[q] != f]:
                g = study.fold_of[p]
                a, b = sorted((f, g))
                probe = P.load(args.generic / "nested" / f"excl{a}_{b}.json")
                per = study.periods(p, args.k, args.gap_h)
                if per is None:
                    continue
                X, label, abs_s = study.patient(p)
                test = PZ.test_windows(abs_s, per)
                base = auroc(label[test], P.score(probe, X[test]))
                if base is None:
                    continue
                generic = study.generic_data({f, g})
                assert p not in {q for q, h in study.fold_of.items() if h not in {f, g}}, "rehearsal patient in generic data"
                for lr, epochs, w in grid:
                    if (f, p, lr, epochs, w) in done:
                        continue
                    t0 = time.time()
                    tuned = personalized_probe(study, probe, generic, X, label, abs_s, per, (lr, epochs, w))
                    a_p = auroc(label[test], P.score(tuned, X[test]))
                    out.writerow([f, p, lr, epochs, w, base, a_p, a_p - base, round(time.time() - t0, 1)])
                    fh.flush()
    rows = pd.read_csv(rows_path, dtype={"patient": str})
    picks = {}
    for f, r in rows.groupby("test_fold"):
        mean = r.groupby(["lr", "epochs", "w"])["gain"].mean().reset_index()
        # ties go to the smallest change from the generic probe
        best = mean.sort_values(["gain", "w", "lr", "epochs"], ascending=[False, True, True, True]).iloc[0]
        picks[int(f)] = {"lr": float(best.lr), "epochs": int(best.epochs), "w": int(best.w),
                         "mean_gain": float(best.gain), "n_rehearsal_patients": int(r.patient.nunique())}
    picks_path.write_text(json.dumps({"k": args.k, "gap_h": args.gap_h, "grid": {"lr": LRS, "epochs": EPOCHS, "w": WEIGHTS},
                                      "folds": picks}, indent=2))
    print(json.dumps(picks, indent=2))


def run(study: Study, args) -> None:
    settings = json.loads((args.out / "personalization_settings.json").read_text())["folds"]
    scores_dir = args.out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    ks, gap = (args.k,), args.gap_h
    cohort = [norm_id(p) for p in args.test_cohort] if args.test_cohort else None
    if not args.test_cohort:
        ks = (1, 3, 5)
        cohort = eligible_patients(study.runs, study.sz, 1, gap, Reading())
    for p in cohort:
        dest = scores_dir / f"sub-{p}.npz"
        if dest.exists():
            continue
        f = study.fold_of[p]
        s = settings[str(f)]
        setting = (s["lr"], s["epochs"], s["w"])
        probe = P.load(args.generic / f"fold{f}.json")
        generic = study.generic_data({f})
        assert p not in {q for q, h in study.fold_of.items() if h != f}, "test patient in generic data"
        X, label, abs_s = study.patient(p)
        first = study.periods(p, ks[0], gap)
        keep = PZ.test_windows(abs_s, first)
        out = {"abs_s": abs_s[keep], "label": label[keep], "generic": P.score(probe, X[keep]).astype(np.float32)}
        for k in ks:
            per = study.periods(p, k, gap)
            if per is None:
                continue
            bg, seiz, ids = PZ.select_windows(abs_s, label, per)
            out[f"k{k}_test_start_s"] = per.test_start_s
            tuned = personalized_probe(study, probe, generic, X, label, abs_s, per, setting)
            out[f"k{k}_personalized"] = P.score(tuned, X[keep]).astype(np.float32)
            bg_w, sz_w = PZ.patient_weights(int(bg.sum()), ids[seiz], s["w"])
            only_bg = tune_variant(probe, generic, X[bg], np.zeros(bg.sum()), np.full(bg.sum(), bg_w), s["lr"], s["epochs"])
            out[f"k{k}_background_only"] = P.score(only_bg, X[keep]).astype(np.float32)
            for seed in (0, 1):
                donor = PZ.choose_donor(p, k, seed, study.fold_of, study.side_of, study.n_seizures)
                assert study.fold_of[donor] != f, "donor from the test patient's fold"
                X_d, id_d = study.donor_seizures(donor, k)
                w_d = PZ.donor_weights(id_d, int(bg.sum()), int(seiz.sum()), s["w"])
                X_p = np.concatenate([X[bg], X_d])
                y_p = np.r_[np.zeros(bg.sum()), np.ones(len(X_d))]
                w_p = np.r_[np.full(bg.sum(), bg_w), w_d]
                other = tune_variant(probe, generic, X_p, y_p, w_p, s["lr"], s["epochs"])
                out[f"k{k}_other_seed{seed}"] = P.score(other, X[keep]).astype(np.float32)
                out[f"k{k}_donor_seed{seed}"] = donor
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, **out)
        tmp.rename(dest)
        print(f"sub-{p}: {sum(1 for key in out if 'personalized' in key)} k values, {keep.sum()} test windows", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["simulate", "run"])
    ap.add_argument("--emb-sub", type=Path, required=True)
    ap.add_argument("--emb-all", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--generic", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--freeze-tag")
    ap.add_argument("--gates-cleared", action="store_true", help="team confirmed the prereg section 14 gates")
    ap.add_argument("--strict-test-periods", action="store_true", help="must match the generic training (W2-1)")
    ap.add_argument("--test-cohort", nargs="*")
    ap.add_argument("--k", type=int, default=PRIMARY_K)
    ap.add_argument("--gap-h", type=float, default=PRIMARY_GAP_H)
    args = ap.parse_args()
    study = Study(args)
    require_allowed(args, study.runs, study.sz)
    {"simulate": simulate, "run": run}[args.command](study, args)


if __name__ == "__main__":
    main()
