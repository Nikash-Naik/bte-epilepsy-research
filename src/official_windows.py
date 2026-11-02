"""Windows cut by the team's official rules (Tanishq, 2026-11-01), in the agreed .npz format.

Stand-in for Tanishq's export so the strongest-model code can be built and tested now; his export
is the official one. Rules (docs/decisions.md W2-5):
  - per run: 0.5-40 Hz band-pass + 50 Hz notch at 256 Hz, then the whole run resampled to 200 Hz
  - 2 s windows, 1 s step, start_s in whole seconds from run start, never crossing runs
  - label 1 = fully inside a seizure, 0 = no overlap; partly overlapping windows dropped
  - dropped if touching an impd event, flat (SD < 0.5 uV on either channel) or saturated
    (>= 5% of samples within 1% of the EDF physical min/max on either channel)
Flat and saturation are tested on the unfiltered signal: this reproduces Tanishq's reference count
for sub-001 exactly (375,899 windows, 317 seizure windows); testing flat on the filtered signal
gives 30 extra windows. "Within 1%" is taken as 1% of the channel's physical range (1% of the
limit value gives the same sub-001 count).

Note: src/windows.py (midpoint labels, placeholder saturation) is the day-3 pilot record; unchanged.
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd

FS_IN, FS_OUT, WIN_S = 256, 200, 2
FLAT_SD_UV = 0.5
SAT_FRACTION, SAT_MARGIN = 0.05, 0.01


def _overlap(starts: np.ndarray, events: pd.DataFrame, mask) -> tuple[np.ndarray, np.ndarray]:
    """For windows [s, s+2): (fully inside any matching event, touching any matching event)."""
    inside = np.zeros(len(starts), bool)
    touch = np.zeros(len(starts), bool)
    for on, dur in events.loc[events["eventType"].map(mask), ["onset", "duration"]].to_numpy():
        end = on + dur
        touch |= (starts < end) & (starts + WIN_S > on)
        inside |= (starts >= on) & (starts + WIN_S <= end)
    return inside, touch


def run_windows(edf: Path, events: pd.DataFrame, run: int) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Kept windows of one run: X (n, 2, 400) float32 at 200 Hz, a table (run, start_s, label), channel names."""
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="error")
    extras = raw._raw_extras[0]
    pmin, pmax = extras["physical_min"][:, None], extras["physical_max"][:, None]
    unfiltered = raw.get_data() * 1e6
    raw.filter(0.5, 40.0, verbose="error").notch_filter(50.0, verbose="error")
    resampled = raw.resample(FS_OUT, verbose="error").get_data() * 1e6

    n_starts = int(unfiltered.shape[1] // FS_IN) - WIN_S + 1
    starts = np.arange(max(n_starts, 0))
    sz_in, sz_touch = _overlap(starts, events, lambda t: str(t).startswith("sz"))
    _, impd_touch = _overlap(starts, events, lambda t: t == "impd")

    margin = SAT_MARGIN * (pmax - pmin)
    near_limit = (unfiltered <= pmin + margin) | (unfiltered >= pmax - margin)
    flat = np.zeros(len(starts), bool)
    saturated = np.zeros(len(starts), bool)
    for i, s in enumerate(starts):
        a, b = s * FS_IN, (s + WIN_S) * FS_IN
        flat[i] = (unfiltered[:, a:b].std(axis=1) < FLAT_SD_UV).any()
        saturated[i] = (near_limit[:, a:b].mean(axis=1) >= SAT_FRACTION).any()

    keep = ~(impd_touch | flat | saturated | (sz_touch & ~sz_in))
    kept = starts[keep]
    X = np.stack([resampled[:, s * FS_OUT:(s + WIN_S) * FS_OUT] for s in kept]).astype(np.float32) \
        if len(kept) else np.empty((0, 2, WIN_S * FS_OUT), np.float32)
    table = pd.DataFrame({"run": run, "start_s": kept, "label": sz_in[keep].astype(np.int8)})
    return X, table, raw.ch_names


def background_subsample(table: pd.DataFrame, patient: str, ratio: int = 10) -> np.ndarray:
    """Row indices of all seizure windows + `ratio` background windows per seizure window.

    RNG np.random.default_rng([0, patient_number]), background drawn without replacement from all
    kept non-seizure windows of the whole recording; all background if there are too few.
    """
    rng = np.random.default_rng([0, int(patient)])
    sz = np.flatnonzero(table["label"].to_numpy() == 1)
    bg = np.flatnonzero(table["label"].to_numpy() == 0)
    n_bg = min(len(bg), ratio * len(sz))
    return np.sort(np.r_[sz, rng.choice(bg, n_bg, replace=False)])
