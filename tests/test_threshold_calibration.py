"""A7 tests. This candidate still requires independent approval before any protected scoring."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from event_scorer import RunWindows
from threshold_calibration import calibrate_thresholds


def test_empty_alarm_on_background_is_accepted_at_zero():
    # A single 1-second positive episode over 24h gives 1 FA/day at t=0.
    r = calibrate_thresholds({'A': RunWindows([0.], [.7])}, calibration_hours=24.,
                             cutoff_source='Pk_bg', targets=(1,2,5))
    assert all(v.cutoff == 0 for v in r)
    assert all(v.calibration_alarm_count == 1 for v in r)


def test_short_pk_requires_zero_alarms_for_1_or_2_but_not_5_fa_day():
    r = calibrate_thresholds({'A': RunWindows([0, 1], [.2, .8])}, calibration_hours=5.,
                             cutoff_source='Pk_generic', targets=(1,2,5))
    assert [v.calibration_alarm_count for v in r] == [0, 0, 1]
    assert r[0].cutoff > 0.5 and r[1].cutoff > 0.5
    assert r[2].cutoff == 0.0
    assert all(v.cutoff_source == 'Pk_generic' for v in r)


def test_different_targets_choose_different_cutoffs():
    # Two runs, long total period; 1/day allows 1 FP, 2/day allows both.
    data = {'A': RunWindows([0], [.8]), 'B': RunWindows([0], [.2])}
    found = calibrate_thresholds(data, calibration_hours=24., cutoff_source='train_fold', targets=(1,2,5))
    assert found[0].calibration_alarm_count == 1
    assert found[1].calibration_alarm_count == 2
    assert found[2].calibration_alarm_count == 2
    assert found[0].cutoff > found[1].cutoff


def test_bad_calibration_inputs_are_rejected():
    with pytest.raises(ValueError):
        calibrate_thresholds({'A': RunWindows([], [])}, calibration_hours=1, cutoff_source='pk')
    with pytest.raises(ValueError):
        calibrate_thresholds({'A': RunWindows([0], [.2])}, calibration_hours=0, cutoff_source='pk')
    with pytest.raises(ValueError):
        calibrate_thresholds({'A': RunWindows([0], [2.0])}, calibration_hours=1, cutoff_source='pk')
    with pytest.raises(ValueError):
        calibrate_thresholds({'A': RunWindows([0], [.2])}, calibration_hours=1, cutoff_source='')
