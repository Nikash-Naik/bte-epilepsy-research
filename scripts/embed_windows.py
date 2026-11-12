"""Turn raw windows into frozen CBraMod embeddings, one patient at a time.

Usage: python scripts/embed_windows.py --windows DIR --out DIR [--log FILE] [patients ...]
  --windows  one sub-XXX.npz per patient (X: n x 2 x 400 at 200 Hz, run, start_s, label[, ch_names])
  --out      one sub-XXX.npz per patient (emb: n x 800 float16, plus run, start_s, label[, ch_names])

Checkpointing: a patient whose output already exists is skipped, and outputs are written to a
temporary name then renamed, so a Colab timeout loses at most the patient in progress.
Budget: every patient appends a row to the log (seconds, device), summed by scripts/gpu_budget.py.
CBraMod is frozen: the same window always gives the same embedding, so this runs once.
"""
import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HUB_ID = "braindecode/cbramod-pretrained"
SCALE = 1 / 100  # CBraMod input in units of 100 uV (as in the day-3 check)


def load_cbramod(device: str):
    from braindecode.models import CBraMod
    model = CBraMod.from_pretrained(HUB_ID, return_encoder_output=True, n_chans=2, n_times=400, sfreq=200)
    return model.eval().to(device)


def embed(model, X: np.ndarray, device: str, batch: int) -> np.ndarray:
    out = np.empty((len(X), 800), np.float16)
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch] * SCALE).to(device)
            out[i:i + batch] = model(x).reshape(len(x), -1).float().cpu().numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("patients", nargs="*")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.log or args.out / "gpu_log.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    model = load_cbramod(device)

    files = sorted(args.windows.glob("sub-*.npz"))
    if args.patients:
        files = [f for f in files if f.stem.split("-")[1] in set(args.patients)]
    for f in files:
        dest = args.out / f.name
        if not dest.exists():
            embed_file(model, f, dest, device, gpu, args.batch, log)


def embed_file(model, f: Path, dest: Path, device: str, gpu: str, batch: int, log: Path) -> int:
    """Embed one patient's raw-window file into dest (atomic), log the time; returns the window count."""
    t0 = time.time()
    d = np.load(f)
    missing = {"X", "run", "start_s", "label"} - set(d.files)
    if missing:
        raise SystemExit(f"{f.name}: missing {sorted(missing)} (has {d.files})")
    X = d["X"].astype(np.float32, copy=False)
    if X.ndim != 3 or X.shape[1:] != (2, 400) or not len(X) == len(d["run"]) == len(d["start_s"]) == len(d["label"]):
        raise SystemExit(f"{f.name}: X {X.shape}, run/start_s/label {len(d['run'])}/{len(d['start_s'])}/{len(d['label'])}")
    emb = embed(model, X, device, batch)
    tmp = dest.with_suffix(".tmp.npz")
    # channel names are optional (Tanishq's files use "channels"); carried through, never read downstream
    extra = {k: d[k] for k in ("ch_names", "channels") if k in d.files}
    np.savez(tmp, emb=emb, run=d["run"], start_s=d["start_s"], label=d["label"], **extra)
    tmp.rename(dest)
    seconds = time.time() - t0
    new = not log.exists()
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "patient", "n_windows", "seconds", "device"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), f.stem, len(emb), round(seconds, 1), gpu])
    print(f"{f.stem}: {len(emb)} windows in {seconds:.1f} s", flush=True)
    return len(emb)


if __name__ == "__main__":
    main()
