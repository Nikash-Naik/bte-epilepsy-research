import sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from smooth_tail import fit_tail
from summarize_smooth import summarize_smooth
sys.path.insert(0,str(Path(sys.argv[1])/'src'))
import event_scorer as E
# Construct well separated synthetic peaks of varying amplitudes. No patient data.
rng=np.random.default_rng(0)
n=4*3600
p=np.full(n,.02)
for i in range(0,n-60,360):
    p[i:i+40]=rng.uniform(.1,.95)
rw={'1':E.RunWindows(np.arange(n,dtype=float),p)}
res,diag,knots,status=fit_tail(rw,(n+1)/3600,E)
assert status=='ok', (status,diag)
assert all(res[r]['status']=='ok' for r in (1,2,5)),res
assert res[1]['cutoff']>res[2]['cutoff']>res[5]['cutoff']
for r,v in res.items():
    assert 0<v['cutoff']<1 and abs(v['expected_calibration_alarms']-r*(n+1)/3600/24)<1e-12
    assert v['calibration_alarms']==len(E.alarms_for_run(rw['1'],v['cutoff']))
assert fit_tail({'1':E.RunWindows(np.arange(n,dtype=float),np.full(n,.5))},4,E)[3]!='ok'
rows=[]
for pid in ('a','b','c'):
 for c in ('B_short_in_sample','C_gap'):
  for method in ('integer','smooth'):
   a=(1 if c=='C_gap' else 0)*(2 if method=='smooth' else 1)
   rows.append(dict(patient_id=pid,variant='personalized',condition=c,method=method,target_fa_per_24h=1,status='ok' if not(pid=='c' and c=='C_gap' and method=='smooth') else 'bad_fit',sensitivity=.4+a*.05,fa_per_24h=4+a,calibration_hours=4,cap=0,calibration_alarms=0))
with tempfile.TemporaryDirectory() as tmp:
 summarize_smooth(pd.DataFrame(rows),tmp)
 d=pd.read_csv(Path(tmp)/'paired_contrasts.csv')
 x=d[(d.method=='difference_in_differences')&(d.metric=='fa_per_24h')].iloc[0]
 assert x.n==2 and x.mean_difference==1 and x.mean_a==2 and x.mean_b==1
print('PASS: monotonic fitted thresholds, exact event counts, constant-score failure, paired common-cohort contrasts')
