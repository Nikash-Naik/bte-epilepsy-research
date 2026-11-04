"""Targeted regression tests for confirmed SeizeIT2 time boundaries.
Run from code/: python -I tests/test_protocol_boundaries.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import seizeit2_protocol as P

def run():
    # Seizures 1 and 2 share run 1. Seizure 2 is masked at k=1 but sets gap anchor.
    rec = pd.DataFrame([
        ('sub-001', 1, 4*3600, 'generalized'),
        ('sub-001', 2, 8*3600, 'generalized'),
        ('sub-001', 3, 2*3600, 'generalized'),
    ], columns=['patient_id','run','duration_s','montage'])
    sz = pd.DataFrame([
        ('sub-001',1,3600,60), ('sub-001',1,7200,120),
        ('sub-001',2,5*3600,60), ('sub-001',3,3600,60),
    ],columns=['patient_id','run','onset_s','duration_s'])
    x=P.compute_period(rec,sz,'sub-001',1,6)
    assert x['eligible'], x
    anchor=2+120/3600
    assert abs(x['gap_anchor_h']-anchor)<1e-9, x
    assert abs(x['test_start_h']-(anchor+6))<1e-9, x
    assert x['test_first_run']==2, x
    assert abs(x['test_first_run_offset_s']-(anchor+6-4)*3600)<1e-6, x
    assert x['n_test_seizures']==2, x
    # Switch only in final run: every test run must have same montage.
    changed=rec.copy();changed.loc[changed.run==3,'montage']='left'
    y=P.compute_period(changed,sz,'sub-001',1,6)
    assert not y['eligible'] and y['reason']=='electrode_side_changed',y
    # Later masked seizure end must be used even if k-th seizure ended earlier.
    mask=P.masked_intervals(P.patient_recordings(rec,'sub-001'),P.patient_seizures(sz,'sub-001'),1)
    assert len(mask)==1 and mask.iloc[0]['run']==1
    print('TARGETED BOUNDARY TESTS PASSED')
if __name__=='__main__':run()
