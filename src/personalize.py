"""Personalization of the strongest model: probe only, following the proposal's rule table.

Each function maps to a row of that table:
  - which of a patient's windows may be used (`select_windows`): personalization-period background
    plus the windows of exactly the first k seizures; later seizures in the period are masked with
    60 s either side; test-period windows are never returned for training.
  - how much each window counts (`patient_weights`, `donor_weights`): patient weight w, seizure and
    background balanced within the patient, each of the k seizures carrying equal total weight.
  - how the probe changes (`fine_tune`): it starts from the generic probe and keeps training on
    generic plus patient data (docs/decisions.md W2-2). CBraMod itself is never updated.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from eligibility import test_start

WIN_S = 2
MASK_MARGIN_S = 60  # proposal [assumption], kept by the pilot


@dataclass
class Periods:
    k: int
    gap_h: float
    pers_end_s: float       # end of the run holding seizure k
    test_start_s: float
    first_k: pd.DataFrame   # the seizures the patient's model may learn from
    masked: pd.DataFrame    # later seizures inside the personalization period


def periods(runs: pd.DataFrame, sz: pd.DataFrame, k: int, gap_h: float) -> Periods | None:
    """One patient's periods at (k, gap), or None if ineligible. runs, sz: that patient's rows."""
    start = test_start(runs, sz, k, gap_h)
    if start is None:
        return None
    sz = sz.sort_values("abs_onset_s")
    pers_run = sz.iloc[k - 1]["run"]
    in_pers = sz[sz["run"] <= pers_run]
    return Periods(k, gap_h, float(runs.loc[runs["run"] <= pers_run, "end_s"].max()), start,
                   in_pers.iloc[:k], in_pers.iloc[k:])


def absolute_start(run: np.ndarray, start_s: np.ndarray, runs: pd.DataFrame) -> np.ndarray:
    """Window start on the patient's recorded-time axis."""
    return runs.set_index("run")["start_s"].loc[run].to_numpy() + start_s


def seizure_ids(abs_s: np.ndarray, label: np.ndarray, seizures: pd.DataFrame) -> np.ndarray:
    """For each window, the index of the listed seizure it lies fully inside, else -1."""
    ids = np.full(len(abs_s), -1)
    for j, (on, end) in enumerate(zip(seizures["abs_onset_s"], seizures["abs_end_s"])):
        inside = (label == 1) & (abs_s >= on) & (abs_s + WIN_S <= end) & (ids == -1)
        ids[inside] = j
    return ids


def select_windows(abs_s: np.ndarray, label: np.ndarray, p: Periods) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks (background, first-k seizure) for training, and seizure id per window."""
    in_pers = abs_s + WIN_S <= p.pers_end_s
    masked = np.zeros(len(abs_s), bool)
    for on, end in zip(p.masked["abs_onset_s"], p.masked["abs_end_s"]):
        masked |= (abs_s < end + MASK_MARGIN_S) & (abs_s + WIN_S > on - MASK_MARGIN_S)
    ids = seizure_ids(abs_s, label, p.first_k)
    background = in_pers & (label == 0) & ~masked
    seizure = in_pers & (ids >= 0) & ~masked
    assert not ((background | seizure) & (abs_s + WIN_S > p.test_start_s)).any(), "test-period window in training"
    return background, seizure, ids


def test_windows(abs_s: np.ndarray, p: Periods) -> np.ndarray:
    return abs_s >= p.test_start_s


def _per_seizure(ids: np.ndarray, total: float) -> np.ndarray:
    """Weights giving each seizure the same total, whatever its length."""
    uniq, counts = np.unique(ids, return_counts=True)
    per = dict(zip(uniq, total / len(uniq) / counts))
    return np.array([per[i] for i in ids])


def patient_weights(n_background: int, seizure_id: np.ndarray, w: float) -> tuple[float, np.ndarray]:
    """Background weight per window, seizure weight per window.

    Seizure and background each total w * n/2 (n = the patient's windows), so a window counts w
    times as much as an average generic window, with classes balanced inside the patient.
    """
    n = n_background + len(seizure_id)
    return w * n / (2 * n_background), _per_seizure(seizure_id, w * n / 2)


def donor_weights(donor_id: np.ndarray, n_background: int, n_own_seizure: int, w: float) -> np.ndarray:
    """Donor seizure weights with the same total seizure weight as the patient's own would have."""
    return _per_seizure(donor_id, w * (n_background + n_own_seizure) / 2)


def choose_donor(patient: str, k: int, seed: int, fold_of: dict, side_of: dict, n_seizures: dict) -> str:
    """A donor from another fold, same electrode side, with at least k seizures, fixed by the seed."""
    rng = np.random.default_rng([seed, int(patient)])
    pool = sorted(q for q in fold_of if fold_of[q] != fold_of[patient] and side_of.get(q) == side_of[patient])
    for q in rng.permutation(pool):
        if n_seizures[q] >= k:
            return str(q)
    raise ValueError(f"no donor for sub-{patient} at k={k}")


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
    mean, scale = torch.tensor(probe["mean"], dtype=torch.float32), torch.tensor(probe["scale"], dtype=torch.float32)
    X = torch.from_numpy(np.concatenate([X_g, X_p]).astype(np.float32))
    y = torch.from_numpy(np.r_[y_g, y_p].astype(np.float32))
    sw = torch.from_numpy(np.r_[w_g, w_p].astype(np.float32))
    coef = torch.tensor(probe["coef"], dtype=torch.float32, requires_grad=True)
    bias = torch.tensor(probe["intercept"], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([coef, bias], lr=lr)
    total = sw.sum()
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), batch):
            b = order[i:i + batch]
            logits = ((X[b] - mean) / scale) @ coef + bias
            per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[b], reduction="none")
            loss = (sw[b] * per).sum() / sw[b].sum() + 0.5 * (coef @ coef) / total
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"mean": probe["mean"], "scale": probe["scale"], "coef": coef.detach().tolist(),
            "intercept": float(bias.detach()), "lr": lr, "epochs": epochs}
