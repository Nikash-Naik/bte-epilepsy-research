"""Exact Numba/Python parity, including refractory and split edge cases.

Both engines must search ALL distinct smoothed-score cutoffs; never use
binary search on a metric that can change non-monotonically.
"""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from event_scorer import RunWindows
from threshold_calibration import calibrate_thresholds, njit

@pytest.mark.skipif(njit is None, reason='Numba optional for small tests')
@pytest.mark.parametrize('seed', range(15))
def test_full_cutoff_search_engines_identical(seed):
    rng=np.random.default_rng(seed)
    windows={}
    for r in range(3):
        n=70
        starts=np.arange(n, dtype=float)
        starts[21:]+=3.0
        starts[43:]+=2.0
        scores=rng.choice(np.arange(0.05, 0.96, 0.05),size=n).astype(float)
        scores[10] = np.nan
        scores[55] = np.nan
        windows[str(r)] = RunWindows(starts,scores)
    slow=calibrate_thresholds(windows,calibration_hours=1.5,cutoff_source='earlier',
                                allow_over_one=True,engine='python')
    fast=calibrate_thresholds(windows,calibration_hours=1.5,cutoff_source='earlier',
                                allow_over_one=True,engine='numba')
    assert [(x.cutoff,x.calibration_alarm_count,x.candidate_rank) for x in slow] == [
        (x.cutoff,x.calibration_alarm_count,x.candidate_rank) for x in fast]

@pytest.mark.skipif(njit is None, reason='Numba optional for small tests')
def test_long_episode_split_and_refractory_parity():
    starts=np.arange(2000,dtype=float)
    scores=np.ones(2000)*.9
    scores[900:1000] = .1
    w={'a':RunWindows(starts,scores)}
    slow=calibrate_thresholds(w,calibration_hours=24,cutoff_source='earlier',engine='python')
    fast=calibrate_thresholds(w,calibration_hours=24,cutoff_source='earlier',engine='numba')
    assert slow==fast


def test_over_one_requires_explicit_signoff():
    w={'a': RunWindows([0, 1, 2], [1.,1.,1.])}
    with pytest.raises(RuntimeError,match='explicit team approval'):
        calibrate_thresholds(w,calibration_hours=1,cutoff_source='earlier')
    out=calibrate_thresholds(w,calibration_hours=1,cutoff_source='earlier',allow_over_one=True)
    assert all(x.cutoff > 1 for x in out)


def test_refractory_alarm_count_is_not_monotone():
    from event_scorer import smooth_run, alarms_from_smoothed
    rng=np.random.default_rng(4)
    scores=rng.choice([.02,.2,.3,.5,.65,.8,.95],size=1050)
    starts,smoothed=smooth_run(RunWindows(np.arange(1050,dtype=float),scores))
    cutoffs=np.unique(np.r_[0,np.nextafter(smoothed,np.inf)])[::3]
    counts=[len(alarms_from_smoothed(starts,smoothed,float(c))) for c in cutoffs]
    assert any(b>a for a,b in zip(counts,counts[1:])), 'A7 count must not assume monotonicity'
