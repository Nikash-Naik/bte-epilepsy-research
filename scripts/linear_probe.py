"""Day-3 linear probe: frozen foundation-model embeddings -> logistic regression, AUROC on held-out patients.

Usage: python scripts/linear_probe.py --model cbramod [--data DIR]
The split and the decision rule are read from results/day3_rule.json, which must be committed
BEFORE the probe is run. Refuses any patient not in results/pilot_patients.csv.

Windows: every kept seizure window + a fixed random sample of background windows
(--bg_per_sz per seizure window, seed 0). Random background subsampling leaves the expected
AUROC unchanged, because AUROC only compares seizure scores with background scores.
Writes results/day3_check.json.
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from smoke_test import DATA, MODELS, load_model, prepare  # noqa: E402
from windows import extract, index_windows, load_run  # noqa: E402


def patient_windows(patient: str, data: Path, bg_per_sz: int, rng) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for edf in sorted((data / "data" / "ds005873").glob(f"sub-{patient}/ses-*/eeg/*_eeg.edf")):
        rel = edf.relative_to(data / "data" / "ds005873")
        events = pd.read_csv(data / "ds005873" / rel.with_name(edf.name.replace("_eeg.edf", "_events.tsv")), sep="\t")
        signal, sfreq, _ = load_run(edf)
        meta = index_windows(signal, sfreq, events)
        meta = meta[meta["drop"] == ""]
        sz = meta.loc[meta.label == 1, "start"].to_numpy()
        bg = meta.loc[meta.label == 0, "start"].to_numpy()
        bg = rng.choice(bg, min(len(bg), max(bg_per_sz * len(sz), 50)), replace=False)
        xs.append(extract(signal, sfreq, np.r_[sz, bg]))
        ys.append(np.r_[np.ones(len(sz)), np.zeros(len(bg))])
    return np.concatenate(xs), np.concatenate(ys)


def embed(model, x: np.ndarray, cfg: dict, device: str, batch: int = 256) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            e = model(prepare(x[i:i + batch], cfg).to(device))
            out.append(e.reshape(e.shape[0], -1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="cbramod")
    ap.add_argument("--data", type=Path, default=DATA)
    args = ap.parse_args()

    rule_path = REPO / "results" / "day3_rule.json"
    if not rule_path.exists():
        sys.exit("Write results/day3_rule.json (threshold, metric, fallback) and commit it before running.")
    committed = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", str(rule_path)]).returncode == 0
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", str(rule_path)],
                             capture_output=True).returncode == 0
    if not (committed and tracked):
        sys.exit("results/day3_rule.json has uncommitted changes: commit it before running the probe.")
    rule = json.loads(rule_path.read_text())
    args.train, args.test = rule["patients"]["train"], rule["patients"]["test"]
    args.bg_per_sz = rule["windows"]["background_per_seizure_window"]
    pilots = set(pd.read_csv(REPO / "results" / "pilot_patients.csv", dtype={"patient": str})["patient"])
    if not set(args.train + args.test) <= pilots or set(args.train) & set(args.test):
        sys.exit("Every patient must be in results/pilot_patients.csv, and train/test must not overlap.")

    cfg, rng = MODELS[args.model], np.random.default_rng(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, 2, int(2 * cfg["sfreq"]), cfg["sfreq"]).to(device)

    def build(patients):
        E, Y, P = [], [], []
        for p in patients:
            x, y = patient_windows(p, args.data, args.bg_per_sz, rng)
            E.append(embed(model, x, cfg, device)); Y.append(y); P += [p] * len(y)
        return np.concatenate(E), np.concatenate(Y), np.array(P)

    e_tr, y_tr, _ = build(args.train)
    e_te, y_te, p_te = build(args.test)
    probe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    probe.fit(e_tr, y_tr)
    s = probe.predict_proba(e_te)[:, 1]

    per_patient = {p: float(roc_auc_score(y_te[p_te == p], s[p_te == p]))
                   for p in args.test if 0 < y_te[p_te == p].sum() < (p_te == p).sum()}
    median = float(np.median(list(per_patient.values()))) if per_patient else None
    threshold = rule["decision"]["threshold"]
    passed = median is not None and median >= threshold
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {
        "date": str(date.today()), "commit": commit, "model": args.model, "checkpoint": cfg["hub_id"],
        "train_patients": args.train, "test_patients": args.test,
        "n_windows": {"train": int(len(y_tr)), "train_seizure": int(y_tr.sum()),
                      "test": int(len(y_te)), "test_seizure": int(y_te.sum())},
        "bg_per_sz": args.bg_per_sz, "label_rule": "window midpoint inside seizure",
        "decision_metric": rule["decision"]["metric"],
        "auroc_per_patient_median": median,
        "threshold": threshold,
        "passed": passed,
        "chosen_strongest_model": rule["decision"]["if_pass"] if passed else rule["decision"]["if_fail"],
        "auroc_per_patient": per_patient,
        "auroc_pooled_reported_only": float(roc_auc_score(y_te, s)),
        "leakage_flag": any(v > 0.95 for v in per_patient.values()) or float(roc_auc_score(y_te, s)) > 0.95,
        "rule_file": "results/day3_rule.json",
    }
    (REPO / "results" / "day3_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
