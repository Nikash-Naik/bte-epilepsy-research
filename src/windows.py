"""Cut one SeizeIT2 run into labelled 2 s windows, following the proposal's cleaning rules.

Cleaning: 0.5-40 Hz band-pass, 50 Hz notch, 2 s windows with 1 s hop, impd windows dropped,
flat or saturated windows dropped (and counted so they can be logged).

Label rule (DECISION for the team; default below): a window is a seizure window if its
midpoint lies inside an annotated seizure. Alternatives: any overlap, or full containment.

Runs can be 30+ hours, so window statistics come from cumulative sums and only the windows a
caller asks for are copied out (`extract`).
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WIN_S, HOP_S = 2.0, 1.0
FLAT_STD_UV = 0.5      # [assumption] std below this (µV) on any channel = flat
SATURATED_UV = 3000.0  # [assumption] |amplitude| above this (µV) on any channel = saturated


def load_run(edf: Path) -> tuple[np.ndarray, float, list[str]]:
    """Filtered signal in µV as float32 (n_chans, n_samples), sampling rate, channel names."""
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="error")
    raw.filter(0.5, 40.0, verbose="error")
    raw.notch_filter(50.0, verbose="error")
    return (raw.get_data() * 1e6).astype(np.float32), raw.info["sfreq"], raw.ch_names


def index_windows(signal: np.ndarray, sfreq: float, events: pd.DataFrame) -> pd.DataFrame:
    """One row per window: start sample, start_s, label, and drop reason ('' = kept)."""
    win, hop = int(WIN_S * sfreq), int(HOP_S * sfreq)
    starts = np.arange(0, signal.shape[1] - win + 1, hop)
    mid_s = (starts + win / 2) / sfreq

    def inside(match) -> np.ndarray:
        rows = events[events["eventType"].map(match)]
        hit = np.zeros(len(starts), dtype=bool)
        for on, dur in zip(rows["onset"], rows["duration"]):
            hit |= (mid_s >= on) & (mid_s < on + dur)
        return hit

    x = signal.astype(np.float64)
    c1 = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
    c2 = np.pad(np.cumsum(x * x, axis=1), ((0, 0), (1, 0)))
    s1, s2 = c1[:, starts + win] - c1[:, starts], c2[:, starts + win] - c2[:, starts]
    std = np.sqrt(np.maximum(s2 / win - (s1 / win) ** 2, 0))
    peak = sliding_window_view(np.abs(signal), win, axis=1)[:, starts].max(axis=2)

    flat = (std < FLAT_STD_UV).any(axis=0)
    saturated = (peak > SATURATED_UV).any(axis=0)
    is_impd = inside(lambda t: t == "impd")
    reason = np.select([is_impd, flat, saturated], ["impd", "flat", "saturated"], default="")
    return pd.DataFrame({
        "start": starts, "start_s": starts / sfreq,
        "label": inside(lambda t: str(t).startswith("sz")).astype(int), "drop": reason,
    })


def extract(signal: np.ndarray, sfreq: float, starts: np.ndarray) -> np.ndarray:
    """Copy out the windows beginning at the given sample indices: (n, n_chans, n_times)."""
    win = int(WIN_S * sfreq)
    return np.stack([signal[:, s:s + win] for s in starts]) if len(starts) else np.empty((0, signal.shape[0], win), np.float32)
