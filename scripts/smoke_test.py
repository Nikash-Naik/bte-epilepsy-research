"""Day-3 smoke test: does a frozen foundation model accept 2 behind-the-ear channels?

Usage: python scripts/smoke_test.py --model cbramod --patient 120 [--data DIR]
Runs on CPU or GPU. Uses pilot patients only (check results/pilot_patients.csv first).

"Accepts" means all four checks pass:
  1. forward pass runs on a (batch, 2, n_times) tensor
  2. no NaNs in the embeddings
  3. embeddings are not constant across windows
  4. seizure and background windows give visibly different embeddings
Writes results/smoke_<model>.json; combine these into results/smoke.json by hand.
"""
import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from windows import extract, index_windows, load_run  # noqa: E402

DATA = Path.home() / "algoverse research"

# Per-model settings, read from braindecode 1.8.1 source / model cards. Verify before trusting.
MODELS = {
    "cbramod": {
        "hub_id": "braindecode/cbramod-pretrained",
        "sfreq": 200,       # pretrained on TUEG at 200 Hz; patch = 200 samples = 1 s
        "scale": 1 / 100,   # [check] original CBraMod code feeds signals in units of 100 µV
        "channel_names_needed": False,
    },
    "biot": {
        "hub_id": "braindecode/biot-pretrained-six-datasets-18chs",
        "sfreq": 200,       # warns if not 200 Hz
        "scale": None,      # [check] original BIOT normalizes each channel by its 95th percentile |x|
        "channel_names_needed": True,  # learned token per index of an 18-ch bipolar montage
        "note": "six-datasets checkpoint was pretrained on CHB-MIT training data",
    },
}


def load_model(name: str, n_chans: int, n_times: int, sfreq: int):
    from braindecode.models import BIOT, CBraMod
    cfg = MODELS[name]
    if name == "cbramod":
        model = CBraMod.from_pretrained(cfg["hub_id"], return_encoder_output=True,
                                        n_chans=n_chans, n_times=n_times, sfreq=sfreq)
    else:
        model = BIOT.from_pretrained(cfg["hub_id"], return_feature=True,
                                     n_chans=n_chans, n_times=n_times, sfreq=sfreq)
    return model.eval()


def prepare(x: np.ndarray, cfg: dict) -> torch.Tensor:
    """Resample 256 Hz -> model rate, then scale. x: (n, chans, 512) in µV."""
    x = resample_poly(x, cfg["sfreq"], 256, axis=-1)
    if cfg["scale"] is not None:
        x = x * cfg["scale"]
    else:
        x = x / (np.quantile(np.abs(x), 0.95, axis=-1, keepdims=True) + 1e-8)
    return torch.tensor(x, dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="cbramod")
    ap.add_argument("--patient", default="120")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--n", type=int, default=32, help="windows per class")
    args = ap.parse_args()
    cfg = MODELS[args.model]
    rng = np.random.default_rng(0)

    sz_x, bg_x, ch_names = [], [], None
    for edf in sorted((args.data / "data" / "ds005873").glob(f"sub-{args.patient}/ses-*/eeg/*_eeg.edf")):
        events = pd.read_csv(args.data / "ds005873" / edf.relative_to(args.data / "data" / "ds005873")
                             .with_name(edf.name.replace("_eeg.edf", "_events.tsv")), sep="\t")
        signal, sfreq, ch_names = load_run(edf)
        meta = index_windows(signal, sfreq, events)
        meta = meta[meta["drop"] == ""]
        sz_x.append(extract(signal, sfreq, meta.loc[meta.label == 1, "start"].to_numpy()))
        bg = meta.loc[meta.label == 0, "start"].to_numpy()
        bg_x.append(extract(signal, sfreq, rng.choice(bg, min(len(bg), args.n), replace=False)))
    sz_x, bg_x = np.concatenate(sz_x), np.concatenate(bg_x)
    sz_x = sz_x[rng.choice(len(sz_x), min(len(sz_x), args.n), replace=False)]
    bg_x = bg_x[rng.choice(len(bg_x), min(len(bg_x), args.n), replace=False)]

    x = prepare(np.concatenate([sz_x, bg_x]), cfg)
    y = np.r_[np.ones(len(sz_x)), np.zeros(len(bg_x))]
    checks, error = {}, None
    try:
        model = load_model(args.model, x.shape[1], x.shape[2], cfg["sfreq"])
        with torch.no_grad():
            emb = model(x)
        emb = emb.reshape(len(x), -1).numpy()
        checks["forward_pass"] = True
        checks["no_nans"] = bool(np.isfinite(emb).all())
        checks["not_constant"] = bool(emb.std(axis=0).mean() > 1e-6)
        # standardized distance between class means, vs. the same with shuffled labels
        z = (emb - emb.mean(0)) / (emb.std(0) + 1e-8)
        d = float(np.linalg.norm(z[y == 1].mean(0) - z[y == 0].mean(0)))
        d_null = [float(np.linalg.norm(z[p == 1].mean(0) - z[p == 0].mean(0)))
                  for p in (rng.permutation(y) for _ in range(200))]
        checks["class_separation"] = {"distance": d, "null_95th": float(np.quantile(d_null, 0.95)),
                                      "pass": bool(d > np.quantile(d_null, 0.95))}
        emb_shape = list(emb.shape)
    except Exception as e:  # record the failure; that is a valid smoke-test outcome
        error, emb_shape = f"{type(e).__name__}: {e}", None
        checks["forward_pass"] = False

    import braindecode
    out = {
        "date": str(date.today()), "model": args.model, "checkpoint": cfg["hub_id"],
        "patient": args.patient, "channels": ch_names, "native_sfreq": 256, "model_sfreq": cfg["sfreq"],
        "input_shape": list(x.shape), "embedding_shape": emb_shape, "n_seizure": int(y.sum()),
        "n_background": int(len(y) - y.sum()), "scaling": "x/100 (µV)" if cfg["scale"] else "per-channel 95th pct",
        "channel_handling": "names not required" if not cfg["channel_names_needed"] else "index-mapped (DECISION)",
        "checks": checks, "error": error, "notes": cfg.get("note", ""),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "braindecode": braindecode.__version__, "cuda": torch.version.cuda},
    }
    path = REPO / "results" / f"smoke_{args.model}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
