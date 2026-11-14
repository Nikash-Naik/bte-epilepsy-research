"""Personalization of the strongest model: probe only, following the proposal's rule table.

Each function maps to a row of that table:
  - which of a patient's windows may be used (`select_windows`): personalization-period background
    plus the windows of exactly the first k seizures; later seizures in the period are masked with
    60 s either side; test-period windows are never returned for training.
  - how much each window counts (`patient_weights`, `donor_weights`): the patient's windows total w
    times the generic total, half background and half seizure, each of the k seizures carrying an
    equal share (prereg v1.0 section 6, as implemented in `seizeit2_personalization/code/personalize.py`).
  - how the probe changes (`fine_tune`): it starts from the generic probe and keeps training on
    generic plus patient data (docs/decisions.md W2-2). CBraMod itself is never updated.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

WIN_S = 2
MASK_MARGIN_S = 60  # proposal [assumption], kept by the pilot
TOL_S = 1e-6  # floating-point residue in frozen boundaries (amendment v1.1 A3)


@dataclass
class Periods:
    k: int
    gap_h: float
    pers_end_s: float       # end of the run holding seizure k
    test_start_s: float
    test_end_s: float
    first_k: pd.DataFrame   # the seizures the patient's model may learn from
    masked: pd.DataFrame    # later seizures inside the personalization period


def periods(row: dict, runs: pd.DataFrame, sz: pd.DataFrame) -> Periods:
    """One patient's periods from their eligible row of splits_exact/periods_k.csv. runs, sz: that patient's rows."""
    k, last = int(row["k"]), int(row["pers_last_run"])
    sz = sz.sort_values("abs_onset_s")
    in_pers = sz[sz["run"] <= last]
    span = runs.set_index("run")
    masked = in_pers.iloc[k:].assign(run_start_s=lambda m: span["start_s"].loc[m["run"]].to_numpy(),
                                     run_end_s=lambda m: span["end_s"].loc[m["run"]].to_numpy())
    return Periods(k, float(row["gap_h"]), float(span.loc[last, "end_s"]), float(row["test_start_h"]) * 3600,
                   float(row["test_end_h"]) * 3600, in_pers.iloc[:k], masked)


def absolute_start(run: np.ndarray, start_s: np.ndarray, runs: pd.DataFrame) -> np.ndarray:
    """Window start on the patient's recorded-time axis."""
    return runs.set_index("run")["start_s"].loc[run].to_numpy() + start_s


def seizure_ids(abs_s: np.ndarray, label: np.ndarray, seizures: pd.DataFrame) -> np.ndarray:
    """For each window, the index of the listed seizure it lies fully inside, else -1.

    Listed in onset order, a window inside two overlapping seizures goes to the earlier (A3c).
    """
    ids = np.full(len(abs_s), -1)
    for j, (on, end) in enumerate(zip(seizures["abs_onset_s"], seizures["abs_end_s"])):
        inside = (label == 1) & (abs_s >= on - TOL_S) & (abs_s + WIN_S <= end + TOL_S) & (ids == -1)
        ids[inside] = j
    return ids


def select_windows(abs_s: np.ndarray, label: np.ndarray, p: Periods) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks (background, first-k seizure) for training, and seizure id per window."""
    in_pers = abs_s + WIN_S <= p.pers_end_s + TOL_S
    masked = np.zeros(len(abs_s), bool)
    for z in p.masked.itertuples():  # the margin stays within the seizure's run
        masked |= ((abs_s < z.abs_end_s + MASK_MARGIN_S) & (abs_s + WIN_S > z.abs_onset_s - MASK_MARGIN_S)
                   & (abs_s >= z.run_start_s) & (abs_s < z.run_end_s))
    ids = seizure_ids(abs_s, label, p.first_k)
    background = in_pers & (label == 0) & ~masked
    seizure = in_pers & (ids >= 0) & ~masked
    assert not ((background | seizure) & (abs_s + WIN_S > p.test_start_s + TOL_S)).any(), "test-period window in training"
    return background, seizure, ids


def test_windows(abs_s: np.ndarray, p: Periods) -> np.ndarray:
    return (abs_s >= p.test_start_s - TOL_S) & (abs_s + WIN_S <= p.test_end_s + TOL_S)


def _per_seizure(ids: np.ndarray, total: float) -> np.ndarray:
    """Weights giving each seizure the same total, whatever its length."""
    uniq, counts = np.unique(ids, return_counts=True)
    per = dict(zip(uniq, total / len(uniq) / counts))
    return np.array([per[i] for i in ids])


def patient_weights(n_background: int, seizure_id: np.ndarray, w: float, generic_total: float) -> tuple[float, np.ndarray]:
    """Background weight per window, seizure weight per window: half of w * generic_total each."""
    half = w * generic_total / 2
    return half / n_background, _per_seizure(seizure_id, half)


def donor_weights(donor_id: np.ndarray, w: float, generic_total: float) -> np.ndarray:
    """Donor seizure weights with the same total seizure weight as the patient's own would have."""
    return _per_seizure(donor_id, w * generic_total / 2)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """sklearn class_weight='balanced', as used for the generic fit."""
    n, pos = len(y), y.sum()
    return np.where(y == 1, n / (2 * pos), n / (2 * (n - pos)))


def fine_tune(probe: dict, X_g: np.ndarray, y_g: np.ndarray, w_g: np.ndarray,
              X_p: np.ndarray, y_p: np.ndarray, w_p: np.ndarray,
              lr: float, epochs: int, batch: int = 4096, seed: int = 0) -> dict:
    """Continue training the generic probe on generic plus patient data with Adam.

    The standardization stays the generic probe's. The loss is the generic fit's objective: weighted
    logistic loss + L2 (C = 1), divided by total weight. No early stopping and no test data here.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean = torch.tensor(probe["mean"], dtype=torch.float32, device=device)
    scale = torch.tensor(probe["scale"], dtype=torch.float32, device=device)
    # each part goes to the device on its own, so the CPU never holds a second, combined copy
    X = torch.cat([torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device) for a in (X_g, X_p) if len(a)])
    y = torch.from_numpy(np.r_[y_g, y_p].astype(np.float32)).to(device)
    sw = torch.from_numpy(np.r_[w_g, w_p].astype(np.float32)).to(device)
    coef = torch.tensor(probe["coef"], dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.tensor(probe["intercept"], dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([coef, bias], lr=lr)
    total = sw.sum()
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), batch):
            b = order[i:i + batch].to(device)
            logits = ((X[b] - mean) / scale) @ coef + bias
            per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[b], reduction="none")
            loss = (sw[b] * per).sum() / sw[b].sum() + 0.5 * (coef @ coef) / total
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"mean": probe["mean"], "scale": probe["scale"], "coef": coef.detach().cpu().tolist(),
            "intercept": float(bias.detach()), "lr": lr, "epochs": epochs}
