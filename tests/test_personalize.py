"""Tests of the personalization rules on a made-up patient whose right answers are known by hand.

Run with: python -m pytest tests/
Timeline (recorded hours): run 1 = 0-10 h, run 2 = 10-20 h, run 3 = 20-40 h.
Seizures: A at 1 h and B at 5 h (both in run 1), C at 25 h (run 3). Each lasts 60 s.
At k=1: seizure k = A, personalization period = run 1, B is masked, and the 6 h gap runs from the
end of B, so the test period starts at 5 h + 60 s + 6 h, and C is the test seizure.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import personalize as PZ  # noqa: E402

H = 3600


def patient():
    runs = pd.DataFrame({"run": [1, 2, 3], "side": "left", "start_s": [0, 10 * H, 20 * H],
                         "end_s": [10 * H, 20 * H, 40 * H], "duration_s": [10 * H, 10 * H, 20 * H]})
    on = np.array([1 * H, 5 * H, 25 * H])
    sz = pd.DataFrame({"run": [1, 1, 3], "abs_onset_s": on, "abs_end_s": on + 60})
    return runs, sz


def windows(runs, sz):
    """One window per second over the recording, labelled by the official rule."""
    abs_s = np.arange(0, 40 * H - 1)
    inside = np.zeros(len(abs_s), bool)
    for on, end in zip(sz.abs_onset_s, sz.abs_end_s):
        inside |= (abs_s >= on) & (abs_s + 2 <= end)
    return abs_s, inside.astype(int)


def test_periods_match_the_hand_worked_answer():
    runs, sz = patient()
    p = PZ.periods(runs, sz, k=1, gap_h=6)
    assert p.pers_end_s == 10 * H
    assert p.test_start_s == 5 * H + 60 + 6 * H
    assert list(p.first_k.abs_onset_s) == [1 * H]
    assert list(p.masked.abs_onset_s) == [5 * H]


def test_ineligible_patient_gives_none():
    runs, sz = patient()
    assert PZ.periods(runs, sz, k=3, gap_h=6) is None  # only 3 seizures, needs k+1 = 4


def test_training_uses_only_first_k_seizures_and_personalization_background():
    runs, sz = patient()
    p = PZ.periods(runs, sz, 1, 6)
    abs_s, label = windows(runs, sz)
    bg, seiz, _ = PZ.select_windows(abs_s, label, p)
    assert seiz.sum() == 59  # 60 s seizure, 2 s windows, 1 s step
    assert abs_s[seiz].min() == 1 * H
    assert (abs_s[bg] + 2 <= 10 * H).all()  # nothing after the personalization period
    assert not (seiz & (abs_s >= 5 * H)).any()  # later seizures never used


def test_masked_seizure_and_60s_margin_are_excluded():
    runs, sz = patient()
    p = PZ.periods(runs, sz, 1, 6)
    abs_s, label = windows(runs, sz)
    bg, _, _ = PZ.select_windows(abs_s, label, p)
    used = set(abs_s[bg].tolist())
    assert 5 * H - 62 in used  # window ends exactly at the margin's edge
    assert 5 * H - 60 not in used
    assert 5 * H + 30 not in used
    assert 5 * H + 119 not in used
    assert 5 * H + 120 in used


def test_no_test_period_window_can_enter_training():
    runs, sz = patient()
    p = PZ.periods(runs, sz, 1, 6)
    abs_s, label = windows(runs, sz)
    bg, seiz, _ = PZ.select_windows(abs_s, label, p)
    test = PZ.test_windows(abs_s, p)
    assert not ((bg | seiz) & test).any()
    assert label[test].sum() > 0  # the test seizure is in the test period


def test_seizures_get_equal_total_weight_whatever_their_length():
    ids = np.array([0] * 10 + [1] * 90)
    _, w = PZ.patient_weights(1000, ids, w=1)
    assert w[ids == 0].sum() == pytest.approx(w[ids == 1].sum())


def test_seizure_and_background_balanced_and_scaled_by_w():
    ids = np.array([0] * 50)
    for weight in (1, 5):
        bg, sz_w = PZ.patient_weights(950, ids, w=weight)
        assert bg * 950 == pytest.approx(sz_w.sum())
        assert bg * 950 + sz_w.sum() == pytest.approx(weight * 1000)


def test_donor_seizures_carry_the_same_total_weight_as_own():
    own = np.array([0] * 50)
    _, own_w = PZ.patient_weights(950, own, w=5)
    donor = np.array([0] * 7 + [1] * 200)
    assert PZ.donor_weights(donor, 950, len(own), w=5).sum() == pytest.approx(own_w.sum())


def test_donor_is_other_fold_same_side_fixed_by_seed():
    fold = {"001": 1, "002": 1, "003": 2, "004": 2, "005": 3}
    side = {"001": "left", "002": "left", "003": "left", "004": "right", "005": "left"}
    n = {"001": 5, "002": 5, "003": 5, "004": 5, "005": 1}
    d = PZ.choose_donor("001", 3, 0, fold, side, n)
    assert d == "003"  # 002 same fold, 004 other side, 005 too few seizures
    assert PZ.choose_donor("001", 3, 0, fold, side, n) == d


def _toy_fit(lr=0.05, epochs=20):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4)).astype(np.float32)
    y = (X[:, 0] > 1).astype(float)
    probe = {"mean": [0.0] * 4, "scale": [1.0] * 4, "coef": [0.0] * 4, "intercept": 0.0}
    w = PZ.balanced_weights(y)
    empty = np.empty((0, 4), np.float32)
    return probe, PZ.fine_tune(probe, X, y, w, empty, np.empty(0), np.empty(0), lr, epochs, batch=64)


def test_zero_epochs_leaves_the_generic_probe_unchanged():
    probe, out = _toy_fit(epochs=0)
    assert out["coef"] == probe["coef"] and out["intercept"] == probe["intercept"]


def test_training_moves_the_probe_toward_the_signal_and_is_reproducible():
    _, a = _toy_fit()
    _, b = _toy_fit()
    assert a["coef"] == b["coef"]  # same seed, same result
    assert a["coef"][0] > 0.5 and abs(a["coef"][0]) > max(abs(c) for c in a["coef"][1:])
