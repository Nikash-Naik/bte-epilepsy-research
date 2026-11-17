"""A6 v4 frozen toy timelines T1–T16; intended for team review.

Test pre-formed episodes (as docs/event_scorer_spec.md §6 specifies),
plus raw-window-to-alarm end-to-end boundary checks with approved D9.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from event_scorer import (Interval as I, Seizure as S, RunWindows, alarms_for_run,
                          episodes_from_smoothed, postprocess_episodes, score_alarm_events,
                          score_runs)


def run_toy(seizures, episodes, *, dropped=False):
    alarms = {"A": postprocess_episodes([I(*p) for p in episodes])}
    sz = {"A": [S(*p, fully_dropped=dropped) for p in seizures]}
    return score_alarm_events(alarms, sz, test_hours=1., usable_test_hours=1.)


@pytest.mark.parametrize("case,seizures,episodes,tp,fp", [
    ("T1", [(100, 160)], [(120, 130)], 1, 0),
    ("T2", [(100, 160)], [(200, 210)], 1, 0),
    ("T3", [(100, 160)], [(230, 240)], 0, 1),
    ("T4", [(100, 160)], [(75, 80)], 1, 0),
    ("T5", [], [(500, 510), (550, 560)], 0, 1),
    ("T6", [], [(500, 510), (900, 910)], 0, 2),
    ("T7", [(100, 160), (170, 230)], [(150, 180)], 2, 0),
    ("T8", [(100, 160)], [(100, 110), (130, 150)], 1, 0),
    ("T9", [(100, 160)], [], 0, 0),
    ("T12", [], [(0, 600)], 0, 2),
    ("T13", [(200, 260)], [(0, 10), (210, 230)], 0, 1),
    ("T14", [], [(0, 100), (350, 360)], 0, 1),
    ("T15", [(100, 160)], [(0, 600)], 1, 1),
])
def test_frozen_toy_cases(case, seizures, episodes, tp, fp):
    out = run_toy(seizures, episodes)
    assert out["n_detected"] == tp, case
    assert out["n_false_alarms"] == fp, case


def test_T10_run_boundaries_restart_refractory():
    alarms = {"A": postprocess_episodes([I(970, 1000)]),
              "B": postprocess_episodes([I(0, 30)])}
    out = score_alarm_events(alarms, {}, test_hours=1., usable_test_hours=1.)
    assert out["n_false_alarms"] == 2


def test_T11_fully_dropped_seizure_primary_vs_secondary():
    out = run_toy([(100, 160)], [], dropped=True)
    assert out["n_seizures"] == 1
    assert out["n_seizures_fully_dropped"] == 1
    assert out["sensitivity"] == 0
    assert np.isnan(out["sensitivity_seen_only"])


def test_T16_straddling_tail_alarm_neutral():
    alarms = {"A": [I(5, 10)]}
    seizures = {"A": [S(-135, 14, straddles_start=True)]}
    out = score_alarm_events(alarms, seizures, test_hours=1., usable_test_hours=1.)
    assert out["n_seizures"] == 0
    assert out["n_detected"] == 0
    assert out["n_false_alarms"] == 0
    assert out["n_neutral_straddle_alarms"] == 1


def test_real_window_episode_extent_centre_to_end():
    starts = [99, 100, 101, 102]
    smoothed = [0.2, 0.8, 0.8, 0.2]
    assert episodes_from_smoothed(starts, smoothed, 0.5) == [I(101, 103)]


def test_d9_smoothing_no_warmup_and_gap_reset():
    starts = [0, 1, 2, 10, 11]
    scores = [0.8, 0.8, 0.8, 0.2, 0.8]
    # D9 outputs [0.8,0.8,0.8,0.2,0.5]; threshold=0.7
    assert alarms_for_run(RunWindows(starts, scores), 0.7) == [I(1, 4)]


def test_dropped_nan_window_ends_alarm_and_starts_new_average():
    # Drop at start 2; valid score at start 3 must restart mean.
    out = alarms_for_run(RunWindows([0, 1, 2, 3, 4], [0.9, 0.9, float('nan'), 0.9, 0.9]), 0.7)
    # Second would be suppressed by 300 s refractory in same run.
    assert out == [I(1, 3)]


def test_no_cross_run_merge():
    a = postprocess_episodes([I(0, 10)])
    b = postprocess_episodes([I(15, 20)])
    assert len(a) + len(b) == 2


def test_refractory_from_accepted_end_and_suppressed_does_not_restart():
    assert postprocess_episodes([I(0, 5), I(100, 105), I(305, 310)]) == [I(0,5), I(305,310)]


def test_merge_below_90_only():
    # This branch should be unreachable for real 300 s refractory accepted
    # alarms, but it is mandated by A6 and remains in the function.
    from event_scorer import _merge_split
    assert _merge_split([I(0, 10), I(99, 110)]) == [I(0, 110)]
    assert _merge_split([I(0, 10), I(100, 110)]) == [I(0, 10), I(100, 110)]


def test_recorded_hours_denominator_not_window_count():
    a = score_alarm_events({"A": [I(1, 10)]}, {}, test_hours=2, usable_test_hours=1.5)
    assert a["fa_per_24h"] == 12
    assert a["fa_per_24h_usable"] == 16


def test_invalid_windows_rejected():
    with pytest.raises(ValueError):
        alarms_for_run(RunWindows([1, 0], [.2, .3]), .5)


def test_no_cross_run_refractory_on_true_window_pipeline():
    out = score_runs({"A": RunWindows([0], [1.]), "B": RunWindows([0], [1.])},
                     {}, .5, test_hours=1., usable_test_hours=1.)
    assert out["n_false_alarms"] == 2


def test_zero_duration_tolerance_boundary_is_not_overlap():
    # SzCORE any-overlap requires positive-duration overlap, not just touching.
    x=score_alarm_events({'A':[I(65.,70.), I(220.,225.)]},
                         {'A':[S(100.,160.)]}, test_hours=1.,usable_test_hours=1.)
    # Both alarms only TOUCH the expanded seizure [70,220].
    assert x['n_detected']==0
    assert x['n_false_alarms']==2
