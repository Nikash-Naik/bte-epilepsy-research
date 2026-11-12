"""D9 reference tests: three verbatim Week 2 unit cases plus focused checks.

The four remaining legacy tests require ``export_alarms.py`` and test event
annotation, alarm classification, and threshold selection; they are not
included because they are outside the D9-only helper scope.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import alarm_postprocessing as p


def test_30_trailing_not_centered():
    starts=np.arange(40,dtype=float)
    scores=np.zeros(40);scores[30]=1.
    val=p.causal_smooth(starts,scores,30)
    assert val[29]==0
    assert np.isclose(val[30],1/30)
    assert np.isclose(val[31],1/30)
    assert val[0]==0

def test_smooth_resets_on_qc_gap():
    starts=np.array([0.,1.,100.,101.])
    scores=np.array([1.,1.,0.,0.])
    assert np.allclose(p.causal_smooth(starts,scores,30),[1,1,0,0])

def test_refractory_starts_at_episode_end():
    alarms=np.array([[0.,30.],[320.,325.],[330.,340.],[640.,645.]])
    result=p.refractory_filter(alarms,300)
    assert np.allclose(result,[[0,30],[330,340],[640,645]])

def test_d9_fewer_than_30_after_gap_uses_available_windows_immediately():
    # Nikash's explicit D9 regression: the first and second windows after a
    # reset use 1 and 2 valid scores; no 30-window warmup or zero padding.
    starts = np.array([0., 1., 2., 100., 101.])
    scores = np.array([.9, .9, .9, .2, .8])
    got = p.causal_smooth(starts, scores, 30)
    np.testing.assert_allclose(got, [.9, .9, .9, .2, .5])


def test_partial_average_at_start_without_padding():
    got = p.causal_smooth(np.array([0., 1., 2.]), np.array([.2, .4, .6]), 30)
    np.testing.assert_allclose(got, [.2, .3, .4])


def test_smoothing_time_window_not_merely_30_previous_rows():
    # Valid consecutive starts may be 1.5 s apart; the Week 2 function uses
    # time coordinates (seconds - 1), not a row-count-only deque.
    starts = np.arange(30, dtype=float) * 1.5
    scores = np.zeros(30, dtype=float)
    scores[0] = 1.
    got = p.causal_smooth(starts, scores, 30)
    # At t=30, the first (t=0) sample is outside the 29 s lookback.
    assert got[20] == 0.
    assert np.isclose(got[1], .5)


def test_gap_exactly_1_point_5_does_not_reset():
    got = p.causal_smooth(np.array([0., 1.5]), np.array([0., 1.]), 30)
    np.testing.assert_allclose(got, [0., .5])


def test_suppressed_episode_does_not_restart_refractory():
    alarms = np.array([[0., 5.], [100., 105.], [305., 310.]])
    got = p.refractory_filter(alarms, 300)
    np.testing.assert_allclose(got, [[0., 5.], [305., 310.]])


def test_raw_mode_is_numpy_compatible():
    starts = np.array([0., 1., 2.])
    scores = np.array([.2, .4, .6])
    got = p.causal_smooth(starts, scores, 0)
    assert isinstance(got, np.ndarray)
    np.testing.assert_array_equal(got, scores)
    assert got is not scores


def test_refractory_disabled_keeps_original_episodes():
    alarms = np.array([[0., 5.], [10., 15.]])
    np.testing.assert_array_equal(p.refractory_filter(alarms, 0), alarms)
