import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
base=Path('/mnt/data'); out=base/'figure7_input_audit'; path=Path(sys.argv[1]);sys.path.insert(0,str(base/'Figure7_Threshold_Sweep'));import sweep as S
ref,primary=S.load_reference(); rec=pd.read_csv(S.F/'recordings_exact.csv'); sz=pd.read_csv(S.F/'seizures.csv');sz=sz[sz.eventType.astype(str).str.startswith('sz')];pr=primary.set_index('patient_id');prev=pd.read_csv(base/'primary_per_patient.csv').set_index('patient_id');report=[];seen=set();total=0
if "--resume" in sys.argv:
 report=pd.read_csv(out/"patient_audit.csv").to_dict("records");seen={r["patient_id"] for r in report};total=sum(r["n_windows"] for r in report)
resume_seen=seen.copy()
actual=S.sha(path)
print('Expected',S.SCORE_HASH,'actual',actual,flush=True)
def audit(pid,g):
 global total
 if pid in resume_seen: return
 if pid in seen: raise ValueError('Noncontiguous patient '+pid)
 seen.add(pid);total+=len(g)
 row=dict(patient_id=pid,n_windows=len(g),n_seizure_windows=int(g.label.sum()),count_match=len(g)==prev.loc[pid,'n_windows'] and g.label.sum()==prev.loc[pid,'n_seizure_windows'])
 for v in S.VARS:
  for name,fn in [('auroc',roc_auc_score),('auprc',average_precision_score)]:
   col=f'{name}_{v}';row[col+'_abs_diff']=abs(fn(g.label,g[v])-prev.loc[pid,col])
 row['window_metrics_match']=all(row[k]<1e-10 for k in row if k.endswith('_abs_diff'))
 try:
  S.replay_one(pid,ref[ref.patient_id==pid],S.prepare(pid,pr.loc[pid],g,rec,sz));row['original_event_replay']='pass'
 except Exception as e:row['original_event_replay']=str(e)
 report.append(row);print(pid,len(g),row['window_metrics_match'],row['original_event_replay'],flush=True);pd.DataFrame(report).to_csv(out/'patient_audit.csv',index=False)
carry=None
for ch in pd.read_csv(path,compression='gzip',chunksize=250000,float_precision='round_trip'):
 if list(ch.columns)!=S.R.SCORES_HEADER:raise ValueError('wrong header')
 if carry is not None:ch=pd.concat([carry,ch],ignore_index=True)
 boundary=np.flatnonzero(ch.patient_id.to_numpy()!=ch.patient_id.iloc[-1])
 if len(boundary):
  end=boundary[-1]+1
  for pid,g in ch.iloc[:end].groupby('patient_id',sort=False):audit(pid,g)
  carry=ch.iloc[end:].copy()
 else:carry=ch
if carry is not None:audit(carry.patient_id.iloc[0],carry)
d=pd.DataFrame(report);s=dict(expected_sha256=S.SCORE_HASH,actual_sha256=actual,hash_match=actual==S.SCORE_HASH,rows=total,expected_rows=8754514,patients=len(seen),cohort_match=seen==set(pr.index),count_matches=int(d.count_match.sum()),window_metric_matches=int(d.window_metrics_match.sum()),original_event_replay_passes=int((d.original_event_replay=='pass').sum()),new_thresholds_evaluated=0);(out/'audit_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
