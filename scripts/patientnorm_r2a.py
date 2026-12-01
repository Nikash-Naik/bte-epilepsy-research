"""Amendment v1.3 R2a: CBraMod with patient-specific embedding normalization (exploratory).

Same 43 primary patients, k = 3, gap 6 h, same windows, folds, donors, controls and per-fold
personalization settings (lr, epochs, w) as the v1.1 CBraMod run. The only change:

  * every patient's CBraMod embeddings are standardized feature-wise with that patient's own
    background statistics before any probe sees them:
      - training and donor patients: mean/SD of the label-0 windows in their 10:1 subsample file;
      - the scored patient: mean/SD of its P_3 background windows (personalization period, masked
        seizures excluded). No seizure labels and no test-period window enter the statistics.
  * the five generic probes are retrained on the normalized subsample (scripts/train_generic_strong.py,
    unchanged), so generic, personalized, background-only and other-patient all use normalized inputs.

Reuses the v1.1 code unchanged: scripts/export_all_windows.py (Tanishq's export), scripts/embed_windows.py
(frozen CBraMod), scripts/personalize_strong.py run/merge, src/personalize.py.

Subcommands (Colab; see notebooks/02_r2a_patient_norm.ipynb):
  normalize-sub  --emb-sub DIR --out DIR
  run            --emb-sub-pn DIR --generic DIR --splits DIR --features DIR --raw-sub DIR
                 --settings FILE --out DIR --tmp DIR --freeze-tag prereg-v1.1 --gates-cleared
Resumable: finished patients (scores/k3_g6_t3/sub-XXX.parquet) are skipped; rerun after a disconnect.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import personalize as PZ  # noqa: E402
import personalize_strong as PS  # noqa: E402

K, GAP = 3, 6
SD_FLOOR = 1e-6
AMENDMENT_TAG = "prereg-v1.3"


def standardize(emb: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, dict]:
    """Feature-wise z-score of all rows with the mean/SD of `rows` (float32 math, float16 out)."""
    ref = emb[rows].astype(np.float32)
    if len(ref) < 2:
        raise SystemExit(f"only {len(ref)} reference windows for normalization")
    mu, sd = ref.mean(0), np.maximum(ref.std(0), SD_FLOOR)
    z = (emb.astype(np.float32) - mu) / sd
    return z.astype(np.float16), {"n_ref": int(len(ref)), "mean_abs_mu": float(np.abs(mu).mean()), "mean_sd": float(sd.mean())}


def normalize_sub(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.emb_sub.glob("sub-*.npz"))
    assert len(files) == 125, f"expected 125 subsample embedding files, found {len(files)}"
    log = {}
    for f in files:
        d = np.load(f)
        z, info = standardize(d["emb"], d["label"].astype(int) == 0)
        tmp = args.out / (f.stem + ".tmp.npz")
        np.savez(tmp, emb=z, run=d["run"], start_s=d["start_s"], label=d["label"])
        tmp.rename(args.out / f.name)
        log[f.stem] = info
    (args.out / "normalization.json").write_text(json.dumps(
        {"rule": "per patient, feature-wise, mean/SD of label-0 subsample windows", "patients": log}, indent=2))
    print(f"normalized {len(files)} subsample files -> {args.out}")


def tag_commit(tag: str) -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{tag}^{{commit}}"], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"git tag {tag} not found: run git fetch --tags (the run must happen after amendment v1.3 is frozen).")
    return r.stdout.strip()


def run(args) -> None:
    import export_all_windows as EX
    import stream_all_windows as SA

    if REPO in args.out.resolve().parents:
        sys.exit("--out must be outside the repository: scores are never committed.")
    amend_commit = tag_commit(AMENDMENT_TAG)
    args.out.mkdir(parents=True, exist_ok=True)
    emb_all, raw_dir, edf_dir = args.tmp / "emb_all", args.tmp / "raw_all", args.tmp / "edf"
    for d in (emb_all, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    settings_dst = args.out / "personalization_settings.json"
    if settings_dst.exists():
        assert settings_dst.read_bytes() == args.settings.read_bytes(), "OUT holds different personalization settings"
    else:
        shutil.copyfile(args.settings, settings_dst)

    ns_base = dict(emb_sub=args.emb_sub_pn, emb_all=emb_all, splits=args.splits, generic=args.generic, out=args.out,
                   patients="all", freeze_tag=args.freeze_tag, gates_cleared=args.gates_cleared, gap=GAP,
                   w_selection=PS.W_SELECTION, only=None, test_k=None)
    PS.require_allowed(SimpleNamespace(**ns_base))
    study = PS.Study(SimpleNamespace(**ns_base))
    cohort = study.cohort(K, GAP, K)
    assert len(cohort) == 43, f"expected the 43 primary patients, got {len(cohort)}"

    meta_path = args.out / "r2a_meta.json"
    meta = {"amendment": "v1.3 R2a patient-specific normalization (exploratory)", "amendment_tag": AMENDMENT_TAG,
            "amendment_commit": amend_commit, "code_commit": PS.code_commit(),
            "settings_sha256": hashlib.sha256(args.settings.read_bytes()).hexdigest(),
            "generic_probes": sorted(p.name for p in args.generic.glob("fold*.json")),
            "normalization": {"scored_patient": "mean/SD of P_3 background windows (k=3, masked excluded)",
                              "training_and_donor_patients": "mean/SD of label-0 subsample windows",
                              "sd_floor": SD_FLOOR}}
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        old_cmp = {k: v for k, v in old.items() if k != "patients"}
        if old_cmp != meta:
            sys.exit(f"{args.out} was started under different code/settings: use a new --out folder.")
        meta["patients"] = old.get("patients", {})
    else:
        meta["patients"] = {}
    embedder = SA.default_embedder(1024, args.out / "emb_all_gpu_log.csv")
    scores_dir = args.out / "scores" / f"k{K}_g{GAP}_t{K}"

    for i, p in enumerate(cohort, 1):
        if (scores_dir / f"sub-{p}.parquet").exists():
            print(f"[{i}/{len(cohort)}] sub-{p} already done", flush=True)
            continue
        raw = Path(EX.export_patient_all(p, str(raw_dir), feat_dir=str(args.features), tmp=str(edf_dir)))
        print(f"sub-{p}: exported, {SA.check_against_subsample(raw, args.raw_sub / f'sub-{p}.npz')}", flush=True)
        plain = args.tmp / f"plain_sub-{p}.npz"
        embedder(raw, plain)
        raw.unlink()
        d = np.load(plain)
        runs = study.runs[study.runs.patient == p]
        abs_s = PZ.absolute_start(d["run"], d["start_s"], runs)
        per = study.periods(p, K, GAP)
        bg, _, _ = PZ.select_windows(abs_s, d["label"].astype(int), per)
        assert not (bg & (abs_s + PZ.WIN_S > per.test_start_s + PZ.TOL_S)).any(), "test window in normalization"
        z, info = standardize(d["emb"], bg)
        dest = emb_all / f"sub-{p}.npz"
        np.savez(args.tmp / f"z_sub-{p}.npz", emb=z, run=d["run"], start_s=d["start_s"], label=d["label"])
        (args.tmp / f"z_sub-{p}.npz").rename(dest)
        plain.unlink()
        PS.run(study, SimpleNamespace(**(ns_base | {"k": K, "test_k": K, "only": [p]})))
        study.release_patient()
        dest.unlink()
        meta["patients"][p] = info
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[{i}/{len(cohort)}] sub-{p} done", flush=True)
    PS.merge(SimpleNamespace(out=args.out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("normalize-sub")
    a.add_argument("--emb-sub", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("run")
    for name in ("--emb-sub-pn", "--generic", "--splits", "--features", "--raw-sub", "--settings", "--out", "--tmp"):
        b.add_argument(name, type=Path, required=True)
    b.add_argument("--freeze-tag", required=True)
    b.add_argument("--gates-cleared", action="store_true")
    args = ap.parse_args()
    {"normalize-sub": normalize_sub, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
