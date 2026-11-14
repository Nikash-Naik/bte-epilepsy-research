"""CBraMod personalization over every window, one patient at a time, without storing the windows.

For each patient: export every window (scripts/export_all_windows.py, Tanishq's export) -> embed
with frozen CBraMod -> every personalization step that needs this patient -> delete its files.
Only scores, fitted probes, the sealed rehearsal and logs are kept (in --out).

Two passes, because the rehearsal must pick lr/epochs per fold from all rehearsal patients before
any patient is personalized (A4b, docs/decisions.md W2-12):
  1. rehearsal  each rehearsal patient's rows (personalize_strong.py simulate --only), then the
                final simulate picks the settings; it prints settings and SHA-256 only (sealed).
  2. run        each patient through every configuration it belongs to (--configs), then delete.
An embedding made in pass 1 stays on local disk for pass 2 while at least --keep-free-gb GB are
free; otherwise it is deleted and remade in pass 2 (same window -> same embedding).

With --raw-sub (Tanishq's raw_windows_200hz/; required with --patients all), every exported
patient is first checked against its 10:1 subsample file: every subsample window must be in the export, with the same label and the same
EEG to within 0.001 uV. Otherwise the loop stops, before anything is embedded or scored.

Usage (Colab, GPU runtime; !pip install -q awscli first):
  python scripts/stream_all_windows.py --emb-sub DIR --splits DIR --generic DIR --out DIR \\
      --features /content/drive/MyDrive/SeizeIT2/features --tmp /content/stream \\
      --raw-sub /content/drive/MyDrive/SeizeIT2/raw_windows_200hz --w-selection FILE \\
      [--patients all --freeze-tag prereg-v1.1 --gates-cleared] [--configs k3 k1 k5 k1t5 k3t5]
  --configs  kK = k=K tested at k=K; kKt5 = k=K tested on the k=5 test windows (same-patient
             k-curve). Default: all five with --patients all, k1 for the pilot. Order is the run
             order inside each patient. Short on time: --configs k3 (TASK 2); a later run with more
             configs re-exports those patients.
  --sim-k    rehearsal k: 3 with --patients all (fixed by A4b), 1 for the pilot (runbook step 5).
Resumable: rerun the same command after a disconnect; finished rows, patients and files are skipped.
Cache safety: --tmp holds a fingerprint of what made its files (CBraMod weights SHA-256, braindecode,
torch and mne versions, input scale, export settings, code commit, --out, --features). A cached
embedding is reused only if the fingerprint is identical; otherwise every cached file is deleted and
remade. So a cache left by another run (e.g. the Group B practice) or another code version is never used.
Output safety (fails closed): --out/run_fingerprint.json records, on first use, the cache fingerprint
plus everything else that decides the results: SHA-256 of the splits, generic probes, w selection,
annotation tables and subsample embeddings, and --patients/--gap/--sim-k/--freeze-tag. A rerun with
any difference stops before reading or writing --out, so old rehearsal settings or scores are never
kept under new code or inputs; a new kind of run needs a new --out. A folder with results but no
fingerprint is refused too. Each configuration's cohort.json must also match on resume, and merge
refuses configurations scored under different settings or code.
Ends by merging (personalize_strong.py merge): scores_<config>.parquet and scores_variants.parquet.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import subprocess
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import export_all_windows as EX  # noqa: E402
import personalize_strong as PS  # noqa: E402

CONFIGS = {"k3": (3, 3), "k1": (1, 1), "k5": (5, 5), "k1t5": (1, 5), "k3t5": (3, 5)}
TOL_UV = 1e-3


def check_against_subsample(raw_all: Path, raw_sub: Path) -> str:
    """Every subsample window is in the export, same label, same EEG (Tanishq's two exports agree)."""
    a, s = np.load(raw_all), np.load(raw_sub)
    row = {(int(r), int(round(float(t)))): i for i, (r, t) in enumerate(zip(a["run"], a["start_s"]))}
    keys = [(int(r), int(round(float(t)))) for r, t in zip(s["run"], s["start_s"])]
    missing = [k for k in keys if k not in row]
    if missing:
        sys.exit(f"{raw_all.name}: {len(missing)} of {len(keys)} subsample windows are not in the all-window "
                 f"export, e.g. (run, start_s) {missing[:3]}. Stop and check the window lists with Tanishq.")
    idx = np.array([row[k] for k in keys])
    if not (a["label"][idx] == s["label"]).all():
        sys.exit(f"{raw_all.name}: labels differ from the subsample file. Stop and check with Tanishq.")
    diff = float(np.abs(a["X"][idx] - s["X"]).max()) if len(idx) else 0.0
    if diff > TOL_UV:
        sys.exit(f"{raw_all.name}: EEG differs from the subsample file by up to {diff:.4g} uV "
                 "(different filter or mne version?). Stop: both sets must have the same preprocessing.")
    return f"{len(idx)} subsample windows match (max |dX| {diff:.2g} uV)"


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb-sub", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--generic", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--features", type=Path, default=Path(EX.FEAT_DIR))
    ap.add_argument("--tmp", type=Path, default=Path("/content/stream"))
    ap.add_argument("--raw-sub", type=Path, help="raw_windows_200hz/: check each export against it "
                    "(required with --patients all)")
    ap.add_argument("--w-selection", type=Path, default=PS.W_SELECTION)
    ap.add_argument("--patients", choices=["pilot", "all"], default="pilot")
    ap.add_argument("--freeze-tag")
    ap.add_argument("--gates-cleared", action="store_true")
    ap.add_argument("--gap", type=int, default=PS.PRIMARY_GAP_H)
    ap.add_argument("--sim-k", type=int)
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS))
    ap.add_argument("--keep-free-gb", type=float, default=30.0)
    ap.add_argument("--batch", type=int, default=1024)
    args = ap.parse_args(argv)
    args.sim_k = args.sim_k or (PS.PRIMARY_K if args.patients == "all" else 1)
    args.configs = args.configs or (list(CONFIGS) if args.patients == "all" else ["k1"])
    return args


def version(pkg: str):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def default_embedder(batch: int, log: Path):
    """Frozen CBraMod; returns embed(raw_path, dest_path) with .fingerprint() (loads the model once)."""
    state = {}

    def load() -> None:
        if not state:
            import torch
            from embed_windows import HUB_ID, SCALE, embed_file, load_cbramod
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = load_cbramod(device)
            h = hashlib.sha256()
            for name, t in sorted(model.state_dict().items()):
                h.update(name.encode())
                h.update(t.detach().cpu().contiguous().numpy().tobytes())
            state.update(device=device, model=model, fn=embed_file,
                         gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                         fingerprint={"hub_id": HUB_ID, "weights_sha256": h.hexdigest(), "input_scale": SCALE,
                                      "braindecode": version("braindecode"), "torch": version("torch")})

    def embed(raw: Path, dest: Path) -> None:
        load()
        state["fn"](state["model"], raw, dest, state["device"], state["gpu"], batch, log)

    def fingerprint() -> dict:
        load()
        return state["fingerprint"]
    embed.fingerprint = fingerprint
    return embed


def cache_fingerprint(args, embedder) -> dict:
    """Everything that decides the content of a cached per-patient file, plus the run it belongs to."""
    emb = embedder.fingerprint() if hasattr(embedder, "fingerprint") else {"embedder": getattr(embedder, "__qualname__", "custom")}
    return {"embedder": emb, "code_commit": PS.code_commit(), "mne": version("mne"), "out": str(args.out.resolve()),
            "features": str(args.features), "batch": args.batch,
            "export": {"fs": EX.FS_NEW, "window_samples": EX.WIN, "preprocessing": "0.5-40 Hz band-pass, 50 Hz notch, resample"}}


def guard_cache(tmp: Path, fingerprint: dict) -> None:
    """Reuse cached files only if they were made under exactly this fingerprint; otherwise delete them."""
    manifest = tmp / "cache_fingerprint.json"
    cached = [f for d in ("emb_all", "raw_all") for f in (tmp / d).glob("*.npz")]
    old = json.loads(manifest.read_text()) if manifest.exists() else None
    if cached and old != fingerprint:
        why = "no fingerprint" if old is None else "different " + ", ".join(k for k in fingerprint if old.get(k) != fingerprint[k])
        print(f"{tmp}: discarding {len(cached)} cached files ({why}); they will be remade", flush=True)
        for f in cached:
            f.unlink()
    part = manifest.with_suffix(".tmp")
    part.write_text(json.dumps(fingerprint, indent=2))
    os.replace(part, manifest)


def _sha(*blobs: bytes) -> str:
    h = hashlib.sha256()
    for b in blobs:
        h.update(hashlib.sha256(b).digest())
    return h.hexdigest()


def run_fingerprint(args, cache_fp: dict, study) -> dict:
    """Everything that decides the results in --out. A folder is only ever resumed under exactly this.

    configs, --keep-free-gb and --tmp are left out: they do not change any result (each configuration
    has its own folder and cohort.json, so more configurations may be added to a finished run).
    """
    probes = sorted(args.generic.glob("fold*.json")) + sorted((args.generic / "nested").glob("excl*.json"))
    tables = (study.runs[["patient", "run", "duration_s"]].to_csv(index=False).encode(),
              study.sz[["patient", "run", "onset", "duration", "eventType"]].to_csv(index=False).encode())
    sub = [np.ascontiguousarray(a).tobytes() for p in sorted(study.sub) for a in study.sub[p]]
    raw = [f"{f.name}:{f.stat().st_size}".encode() for f in sorted(args.raw_sub.glob("sub-*.npz"))] if args.raw_sub else []
    return {"cache": cache_fp,
            "settings": {"patients": args.patients, "gap": args.gap, "sim_k": args.sim_k, "freeze_tag": args.freeze_tag},
            "inputs": {"splits": {n: _sha((args.splits / n).read_bytes()) for n in ("folds.csv", "periods_k.csv", "donors.csv")},
                       "generic_probes": _sha(*(f"{f.relative_to(args.generic)}".encode() + f.read_bytes() for f in probes)),
                       "w_selection": _sha(args.w_selection.read_bytes()),
                       "annotations": _sha(*tables), "emb_sub": _sha(*sub),
                       "raw_sub_names_sizes": _sha(*raw) if raw else None}}


RESULT_FILES = ("personalization_settings.json", "rehearsal_sealed.csv", "rehearsal_skipped.csv", "stream_state.json")


def _changed(old, new, at="") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        return [c for k in sorted(set(old) | set(new)) for c in _changed(old.get(k), new.get(k), f"{at}{k}.")]
    return [] if old == new else [at.rstrip(".")]


def guard_out(out: Path, fingerprint: dict) -> None:
    """Fail closed: resume --out only under the fingerprint it was started with, never refresh it."""
    path = out / "run_fingerprint.json"
    if path.exists():
        changed = _changed(json.loads(path.read_text()), fingerprint)
        if changed:
            sys.exit(f"{out} holds results made under a different {', '.join(changed)}. A resume must use exactly the "
                     "same code and inputs, or old settings and scores would be kept: use a new --out (and --tmp) folder.")
        return
    found = [n for n in RESULT_FILES if (out / n).exists()] + [str(f.relative_to(out)) for f in (out / "scores").glob("*/*.parquet")]
    if found:
        sys.exit(f"{out} already holds results ({', '.join(found[:4])}) but no run fingerprint, so what made them is "
                 "unknown: use a new --out folder.")
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(fingerprint, indent=2))
    os.replace(part, path)


def main(argv=None, exporter=None, embedder=None) -> None:
    args = parse(argv)
    if args.patients == "all" and args.raw_sub is None:
        sys.exit("--raw-sub is required with --patients all: every primary-run export must be checked "
                 "against its raw_windows_200hz/ subsample file.")
    if REPO in args.out.resolve().parents:
        sys.exit("--out must be outside the repository: scores are never committed.")
    emb_all, raw_dir = args.tmp / "emb_all", args.tmp / "raw_all"
    emb_all.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    exporter = exporter or (lambda p, out: EX.export_patient_all(p, out, feat_dir=str(args.features), tmp=str(args.tmp / "edf")))
    embedder = embedder or default_embedder(args.batch, args.out / "emb_all_gpu_log.csv")
    (raw_dir).mkdir(parents=True, exist_ok=True)
    fingerprint = cache_fingerprint(args, embedder)
    guard_cache(args.tmp, fingerprint)

    def ns(**kw):  # arguments of personalize_strong.py simulate/run
        base = dict(emb_sub=args.emb_sub, emb_all=emb_all, splits=args.splits, generic=args.generic, out=args.out,
                    patients=args.patients, freeze_tag=args.freeze_tag, gates_cleared=args.gates_cleared,
                    gap=args.gap, w_selection=args.w_selection, only=None, test_k=None)
        return SimpleNamespace(**(base | kw))

    PS.require_allowed(ns())
    study = PS.Study(ns())
    guard_out(args.out, run_fingerprint(args, fingerprint, study))  # before anything in --out is read or written
    state_path = args.out / "stream_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"rehearsed": []}

    def save_state() -> None:  # atomic: an interruption leaves the old or the new file, never half of one
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, state_path)

    def emb_path(p):
        return emb_all / f"sub-{p}.npz"

    def ensure(p) -> None:
        if emb_path(p).exists():
            return
        raw = Path(exporter(p, str(raw_dir)))
        note = check_against_subsample(raw, args.raw_sub / f"sub-{p}.npz") if args.raw_sub else "no subsample check"
        print(f"sub-{p}: exported, {note}", flush=True)
        embedder(raw, emb_path(p))
        raw.unlink()

    def drop(p) -> None:
        emb_path(p).unlink(missing_ok=True)

    configs = [(name, *CONFIGS[name]) for name in args.configs]
    cohorts = {name: set(study.cohort(k, args.gap, t)) for name, k, t in configs}
    needed_later = set().union(*cohorts.values())

    # pass 1: rehearsal (sealed), unless the settings are already picked
    settings_path = args.out / "personalization_settings.json"
    if not settings_path.exists():
        cohort = study.cohort(args.sim_k, args.gap, args.sim_k)
        print(f"pass 1 (rehearsal, k={args.sim_k}): {len(cohort)} patients", flush=True)
        for i, p in enumerate(cohort, 1):
            if p in state["rehearsed"]:
                continue
            ensure(p)
            PS.simulate(study, ns(k=args.sim_k, only=[p]))
            study.release_patient()
            state["rehearsed"].append(p)
            save_state()
            free_gb = shutil.disk_usage(args.tmp).free / 1e9
            if p not in needed_later or free_gb < args.keep_free_gb:
                drop(p)
            print(f"[rehearsal {i}/{len(cohort)}] sub-{p} done ({free_gb:.0f} GB free)", flush=True)
        PS.simulate(study, ns(k=args.sim_k))  # picks settings; prints settings and SHA-256 only

    # pass 2: every configuration a patient belongs to, then delete its files
    first = cohorts.get("k3", set())  # the primary 43 first, so k=3 finishes early
    patients = sorted(first) + sorted(needed_later - first)
    print("pass 2 (run): " + ", ".join(f"{n} {len(c)} patients" for n, c in cohorts.items()), flush=True)
    for i, p in enumerate(patients, 1):
        todo = [(name, k, t) for name, k, t in configs if p in cohorts[name]
                and not (args.out / "scores" / f"k{k}_g{args.gap}_t{t}" / f"sub-{p}.parquet").exists()]
        if todo:
            ensure(p)
            for name, k, t in todo:
                PS.run(study, ns(k=k, test_k=t, only=[p]))
            study.release_patient()
        drop(p)
        print(f"[run {i}/{len(patients)}] sub-{p} done ({', '.join(n for n, *_ in todo) or 'already finished'})", flush=True)
    PS.merge(SimpleNamespace(out=args.out))


if __name__ == "__main__":
    main()
