"""Synthetic unit checks using the repository scorer; does not access outcomes."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import heldout_calibration as H
repo = Path(sys.argv[1]).resolve()
sys.path.insert(0,str(repo/'src'))
import event_scorer as E
import threshold_calibration as C
x=pd.DataFrame({'run':[1,1,1,2,2],'start_s':[0.,1.,4.,0.,1.]})
assert H.hours(x)*3600==8
assert H.hours(H.take_late(x,4))*3600==3
assert H.hours(H.take_early(x,4))*3600==3
# Check exact zero cap against frozen exhaustive Python algorithm.
y=pd.DataFrame({'run':np.ones(50,int),'start_s':np.arange(50,dtype=float)})
p=np.linspace(.01,.95,50)
actual=H.calibration(y,p,'synthetic',E,C)
expected=C.calibrate_thresholds(H.runs(y,p,E),calibration_hours=H.hours(y),cutoff_source='synthetic',engine='python')
for e in expected:
    assert actual[e.target_fa_per_24h][0]==e.cutoff
    assert actual[e.target_fa_per_24h][1]==e.calibration_alarm_count==0
print('PASS: window union, duration trimming, exact zero-cap calibration')
