"""Train the generic strongest model: one CBraMod linear probe per fold.

Usage: python scripts/train_generic_strong.py --emb DIR --folds folds.csv --out generic_strong
                                              [--strict-test-periods] [--nested]
  --emb     CBraMod embeddings of the fixed 10:1 background_subsample/ windows (scripts/embed_windows.py)
  --folds   team splits_exact/folds.csv: one row per patient with columns patient_id, fold
  --strict-test-periods   drop every window at or after the patient's earliest test-period start
            (k=1, 6 h gap; later test starts are all at or after it). docs/decisions.md W2-1
  --nested  also train the 10 probes on 3 folds (one per pair of excluded folds) used by the
            personalization simulation (W2-3)

Writes generic_strong/fold{f}.json (+ nested/), and generic_strong/manifest.json recording training
patients, window counts and versions. A probe already on disk is skipped, so reruns resume.
Sanity check: each probe is scored on its held-out Group A patients only (never eligible at any
k or gap), so no primary or Group B patient is scored before the protocol freeze.
"""
import argparse
import itertools
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import probe as P  # noqa: E402
from annotations import load_runs, load_seizures  # noqa: E402
from eligibility import Reading, eligible_patients, test_start  # noqa: E402


def norm_id(p) -> str:
    return str(p).replace("sub-", "").zfill(3)


def groups(runs, sz) -> tuple[set, dict]:
    """Group A (never eligible at any k in {1,3,5}, gap in {0,6,12,24}) and earliest test starts."""
    ever = set()
    for k, g in itertools.product((1, 3, 5), (0, 6, 12, 24)):
        ever |= set(eligible_patients(runs, sz, k, g, Reading()))
    starts = {}
    for p in set(eligible_patients(runs, sz, 1, 6, Reading())):
        starts[p] = test_start(runs[runs.patient == p], sz[sz.patient == p], 1, 6)
    return set(runs.patient) - ever, starts


def load_patient(emb_dir: Path, p: str, runs: pd.DataFrame, cut_s: float | None, dtype=np.float32):
    """Returns (X, y, run, start_s); run/start_s identify each kept window for the leak check."""
    d = np.load(emb_dir / f"sub-{p}.npz")
    X, y = d["emb"].astype(dtype), d["label"].astype(int)
    run, start = d["run"].astype(int), d["start_s"].astype(float)
    if cut_s is not None:
        run_start = runs[runs.patient == p].set_index("run")["start_s"]
        abs_s = run_start.loc[run].to_numpy() + start
        keep = abs_s + 2 <= cut_s  # whole window before the test period starts
        X, y, run, start = X[keep], y[keep], run[keep], start[keep]
    return X, y, run, start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "generic_strong")
    ap.add_argument("--strict-test-periods", action="store_true")
    ap.add_argument("--nested", action="store_true")
    args = ap.parse_args()

    runs = load_runs()
    sz = load_seizures(runs)
    group_a, first_test = groups(runs, sz)
    folds = pd.read_csv(args.folds, dtype=str)
    if "patient" not in folds.columns:  # frozen splits_exact/folds.csv uses patient_id
        folds = folds.rename(columns={"patient_id": "patient"})
    folds["patient"] = folds["patient"].map(norm_id)
    fold_of = dict(zip(folds["patient"], folds["fold"].astype(int)))
    missing = [p for p in fold_of if not (args.emb / f"sub-{p}.npz").exists()]
    if missing:
        sys.exit(f"missing embeddings for {len(missing)} patients, e.g. {missing[:5]}")
    cut = (lambda p: first_test.get(p)) if args.strict_test_periods else (lambda p: None)
    data = {p: load_patient(args.emb, p, runs, cut(p)) for p in fold_of}

    def train(exclude: set[int], path: Path) -> dict:
        patients = sorted(p for p, f in fold_of.items() if f not in exclude)
        assert not {fold_of[p] for p in patients} & exclude, "a held-out fold leaked into training"
        record = {"exclude_folds": sorted(exclude), "train_patients": patients,
                  "n_windows": int(sum(len(data[p][1]) for p in patients)),
                  "n_seizure_windows": int(sum(data[p][1].sum() for p in patients))}
        if path.exists():
            return record | {"status": "existing"}
        X = np.concatenate([data[p][0] for p in patients])
        y = np.concatenate([data[p][1] for p in patients])
        P.save(P.fit_generic(X, y) | record, path)
        print(f"{path.name}: {len(y):,} windows from {len(patients)} patients", flush=True)
        return record | {"status": "trained"}

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"date": str(date.today()), "strict_test_periods": args.strict_test_periods,
                "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                         capture_output=True, text=True).stdout.strip(),
                "probe": "StandardScaler + LogisticRegression(class_weight='balanced', C=1, max_iter=2000)",
                "training_data": "fixed 10:1 background_subsample/ windows, CBraMod embeddings",
                "folds": {}}
    for f in sorted(set(fold_of.values())):
        path = args.out / f"fold{f}.json"
        rec = train({f}, path)
        probe = P.load(path)
        held_a = [p for p, g in fold_of.items() if g == f and p in group_a]
        aurocs = {p: float(roc_auc_score(data[p][1], P.score(probe, data[p][0])))
                  for p in held_a if 0 < data[p][1].sum() < len(data[p][1])}
        rec["sanity_group_a_auroc"] = aurocs
        rec["sanity_group_a_median"] = float(np.median(list(aurocs.values()))) if aurocs else None
        rec["converged"] = probe["converged"]
        manifest["folds"][f] = rec
        print(f"fold {f}: Group A held-out median AUROC {rec['sanity_group_a_median']}", flush=True)
    # Consumed-window manifest for seizeit2_personalization/code/check_generic_runs.py: one row per
    # window used by each main fold's probe. If a probe was "existing", this records the current
    # selection, which matches it only if --strict-test-periods and the embeddings are unchanged.
    consumed = pd.concat([
        pd.DataFrame({"fold": f, "patient_id": f"sub-{p}", "run": data[p][2],
                      "start_s": data[p][3], "label": data[p][1]})
        for f in sorted(set(fold_of.values())) for p in sorted(fold_of) if fold_of[p] != f
    ], ignore_index=True)
    consumed.to_csv(args.out / "consumed_windows.csv.gz", index=False)
    manifest["consumed_windows"] = {"file": "consumed_windows.csv.gz", "rows": int(len(consumed)),
                                    "probes_existing_before_run": [f for f, r in manifest["folds"].items()
                                                                   if r.get("status") == "existing"]}
    if args.nested:
        (args.out / "nested").mkdir(exist_ok=True)
        all_f = sorted(set(fold_of.values()))
        manifest["nested"] = {f"{a}_{b}": train({a, b}, args.out / "nested" / f"excl{a}_{b}.json")
                              for a, b in itertools.permutations(all_f, 2) if a < b}
    import braindecode, sklearn, torch  # noqa: E401
    manifest["versions"] = {"braindecode": braindecode.__version__, "sklearn": sklearn.__version__,
                            "torch": torch.__version__}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
