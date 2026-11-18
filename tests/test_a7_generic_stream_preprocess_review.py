"""Regression tests for separate A7 review-only streaming preprocessor."""
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from a7_generic_stream_preprocess_review import (
    WriteStats, validate_and_smooth, write_one_patient, check_budget
)
from event_scorer import RunWindows, smooth_run


def _frame():
    return pd.DataFrame({
        'run':['a','a','a','a','b','b','b'],
        'start_s':[0.,1.,2.,10.,0.,1.,4.],
        'label':[0,0,1,0,0,0,0],
        'generic_fold0':[0.1,0.5,0.9,0.8,0.3,0.4,0.2],
        'generic_fold2':[0.2]*7,
        'generic_fold3':[0.2]*7,
        'generic_fold4':[0.2]*7,
    })


def test_writes_exact_a6_d9_float64_per_run(tmp_path):
    s=WriteStats()
    with (tmp_path/'start.bin').open('wb') as so, (tmp_path/'smooth.bin').open('wb') as po, \
         (tmp_path/'runs.jsonl').open('w') as ro:
        write_one_patient(_frame(), 'sub-synthetic',1,0,100,so,po,ro,s)
    assert s.patients == 1 and s.runs == 2 and s.rows == 6
    st=np.fromfile(tmp_path/'start.bin',dtype=np.float64)
    sc=np.fromfile(tmp_path/'smooth.bin',dtype=np.float64)
    assert list(st)==[0,1,10,0,1,4]
    rows=[json.loads(line) for line in (tmp_path/'runs.jsonl').read_text().splitlines()]
    assert [(r['start_index_inclusive'],r['stop_index_exclusive']) for r in rows] == [(0,3),(3,6)]
    direct1=smooth_run(RunWindows([0,1,10],[0.1,0.5,0.8]))[1]
    direct2=smooth_run(RunWindows([0,1,4],[0.3,0.4,0.2]))[1]
    np.testing.assert_array_equal(sc,np.concatenate([direct1,direct2]))


def test_no_heldout_patient():
    with pytest.raises(ValueError, match='held-out'):
        list(validate_and_smooth(_frame(),'sub-synthetic',0,0,100))


def test_rejects_wrong_columns():
    with pytest.raises(ValueError, match='columns'):
        list(validate_and_smooth(_frame().drop(columns=['generic_fold0']),'p',1,0,100))


def test_rejects_nonmonotonic_run_timestamps():
    df=_frame()
    df.loc[1,'start_s']=-1
    with pytest.raises(ValueError, match='timestamps'):
        list(validate_and_smooth(df,'p',1,0,100))


def test_rejects_bad_probability():
    df=_frame()
    df.loc[1,'generic_fold0']=1.1
    with pytest.raises(ValueError, match='probabilities'):
        list(validate_and_smooth(df,'p',1,0,100))


def test_rejects_patient_row_budget():
    with pytest.raises(MemoryError, match='safety limit'):
        list(validate_and_smooth(_frame(),'p',1,0,5))


def test_refuses_output_overwrite(tmp_path):
    path=tmp_path/'already_exists'
    path.mkdir()
    with pytest.raises(FileExistsError):
        check_budget(path,min_free_gib=0)


def test_no_cutoffs_or_test_access_in_preprocessor():
    import a7_generic_stream_preprocess_review as x
    assert not hasattr(x, 'search_smoothed')
    assert not hasattr(x, 'score_runs')
