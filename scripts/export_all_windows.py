"""Export EVERY 2 s window for one SeizeIT2 patient as raw 200 Hz EEG (.npz).

Written by Tanishq (2026-11-10); small robustness fixes by Nikash (patient-ID spelling, a clear
message when the aws CLI is missing or a download fails, atomic write, the same two channels in the
same order in every run). Preprocessing unchanged.

Same preprocessing as the Week 2 subsample export (raw_windows_200hz/):
0.5-40 Hz band-pass, 50 Hz notch, resample to 200 Hz, volts -> microvolts.
Checked 2026-11-10 on sub-031 runs 1-2 (356 windows): identical (max |dX| 0.0 uV) to both
raw_windows_200hz/ and src/official_windows.py, with mne 1.13.2.
The window list is the official one in SeizeIT2/features/<patient>.parquet
(QC-bad and partial-overlap windows already removed), in the same order.

Meant to be called one patient at a time inside the embed loop (scripts/stream_all_windows.py):
    path = export_patient_all(p, out_dir="/content/raw_all_tmp")
    ... embed path ... personalize ... then os.remove(path)
so the ~40+ GB of all-window data never has to sit on Drive.
"""
import glob
import os
import shutil
import subprocess

import numpy as np
import pandas as pd

BASE = "/content/drive/MyDrive/SeizeIT2"
FEAT_DIR = f"{BASE}/features"
TMP = "/content/edf_tmp"
FS_NEW = 200
WIN = 2 * FS_NEW  # 400 samples


def sub_id(p) -> str:
    """'31', '031' or 'sub-031' -> 'sub-031' (features/ and OpenNeuro use the sub- form)."""
    return "sub-" + str(p).replace("sub-", "").zfill(3)


def download_runs(p, runs, folder):
    if shutil.which("aws") is None:
        raise SystemExit("aws CLI not found: run  !pip install -q awscli  first.")
    os.makedirs(folder, exist_ok=True)
    cmd = ["aws", "s3", "sync", "--no-sign-request",
           f"s3://openneuro.org/ds005873/{p}/ses-01/eeg/", folder, "--exclude", "*"]
    for r in runs:
        cmd += ["--include", f"*_run-{r:02d}_eeg.edf"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{p}: download failed (exit {done.returncode}):\n{done.stderr.strip()[-2000:]}")


def load_run(folder, r):
    import mne
    found = glob.glob(f"{folder}/*_run-{r:02d}_eeg.edf")
    if not found:
        raise FileNotFoundError(f"no EDF for run {r} in {folder} (download incomplete?)")
    raw = mne.io.read_raw_edf(found[0], preload=True, verbose="ERROR")
    raw.filter(0.5, 40, verbose="ERROR")
    raw.notch_filter(50, verbose="ERROR")
    raw.resample(FS_NEW, verbose="ERROR")
    return raw.get_data() * 1e6, raw.ch_names


def export_patient_all(p, out_dir, feat_dir=FEAT_DIR, tmp=TMP, loader=None, downloader=None):
    p = sub_id(p)
    loader = loader or load_run
    downloader = downloader or download_runs
    win = pd.read_parquet(f"{feat_dir}/{p}.parquet", columns=["run", "start_s", "label"])
    runs = sorted(win["run"].unique())
    folder = f"{tmp}/{p}"
    downloader(p, runs, folder)

    X = np.zeros((len(win), 2, WIN), dtype=np.float32)
    ch_names = None
    run_v = win["run"].values
    start_v = np.rint(win["start_s"].values.astype(float)).astype(np.int64)
    for r in runs:
        data, names = loader(folder, r)          # one run in memory at a time
        names = list(names)
        if len(names) != 2 or data.shape[0] != 2:
            raise ValueError(f"{p} run {r}: expected 2 channels, got {names} (data {data.shape})")
        if ch_names is not None and names != ch_names:
            raise ValueError(f"{p} run {r}: channels {names} differ from earlier runs {ch_names}")
        ch_names = ch_names or names
        rows = np.where(run_v == r)[0]
        s = start_v[rows] * FS_NEW
        if (s + WIN).max() > data.shape[1]:
            raise ValueError(f"{p} run {r}: window runs past end of recording")
        idx = s[:, None] + np.arange(WIN)[None, :]   # (n, 400)
        X[rows] = data[:, idx].transpose(1, 0, 2)    # (n, 2, 400)
        del data

    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{p}.npz"
    tmp_path = f"{out_dir}/{p}.tmp.npz"              # renamed when complete: no half-written files
    np.savez(tmp_path, X=X, run=run_v, start_s=win["start_s"].values, label=win["label"].values,
             channels=np.array(ch_names), ch_names=np.array(ch_names), fs=FS_NEW, units="uV")
    os.replace(tmp_path, path)
    shutil.rmtree(folder, ignore_errors=True)
    return path
