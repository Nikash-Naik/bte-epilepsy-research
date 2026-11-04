"""Real annotation/split leakage audit (does not validate model-consumed windows).
Run from seizeit2_personalization: python code/validate_real_data_leakage.py
"""
from pathlib import Path
import hashlib, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
errors=[]; counts={}
def check(cond, message):
    counts[message]=bool(cond)
    if not cond: errors.append(message)
def load(p):
    path=ROOT/p
    if not path.is_file(): raise SystemExit(f'MISSING {path}')
    return pd.read_csv(path)
def truth(s): return s.astype(str).str.lower().eq('true')
rec=load('data_summary/recordings_exact.csv'); sz=load('data_summary/seizures.csv')
folds=load('splits_exact/folds.csv'); periods=load('splits_exact/periods_k.csv'); donors=load('splits_exact/donors.csv')
check(set(['patient_id','run','duration_s','montage']).issubset(rec.columns),'recordings schema')
check(set(['patient_id','run','onset_s','duration_s']).issubset(sz.columns),'seizures schema')
check(not rec.duplicated(['patient_id','run']).any(),'unique recording IDs')
check(not folds.duplicated('patient_id').any(),'one fold per patient')
check(set(folds.patient_id)==set(rec.patient_id),'all recorded patients assigned a fold')
check(folds.fold.nunique()==5 and folds.fold.value_counts().min()==25 and folds.fold.value_counts().max()==25,'five folds of 25')
check(not periods.duplicated(['patient_id','k','gap_h']).any(),'unique period keys')
check(len(periods)==len(folds)*9,'nine configurations per patient')
check((rec.duration_s>0).all(),'positive recording durations')
check((sz.onset_s>=0).all() and (sz.duration_s>0).all(),'valid seizure offsets and durations')
joined=sz.merge(rec[['patient_id','run','duration_s']],on=['patient_id','run'],how='left',validate='many_to_one',suffixes=('','_recording'))
check(joined.duration_s_recording.notna().all(),'every seizure has a recording')
check((joined.onset_s+joined.duration_s<=joined.duration_s_recording+1e-6).all(),'seizures within run bounds')
foldmap=folds.set_index('patient_id').fold.to_dict()
runmap={pid:g.sort_values('run').reset_index(drop=True).assign(start_s=lambda x:x.duration_s.cumsum()-x.duration_s,end_s=lambda x:x.duration_s.cumsum()) for pid,g in rec.groupby('patient_id')}
seizmap={pid:g.sort_values(['run','onset_s']).reset_index(drop=True) for pid,g in sz.groupby('patient_id')}
failed_period=[]; failed_donor=[]; missing_donor=[]
for row in periods.itertuples(index=False):
    pid=row.patient_id; k=int(row.k); gap=int(row.gap_h)
    rr=runmap[pid]; ss=seizmap.get(pid,pd.DataFrame(columns=sz.columns))
    if len(ss)<k+1:
        expected=False
    else:
        kth_run=int(ss.iloc[k-1]['run']); pr=rr[rr.run<=kth_run]
        last_run_end=float(pr.iloc[-1].end_s)
        in_p=ss[ss.run<=kth_run].merge(rr[['run','start_s']],on='run',validate='many_to_one')
        anchor=float((in_p.start_s+in_p.onset_s+in_p.duration_s).max())
        start=max(last_run_end,anchor+gap*3600)
        test_runs=rr[rr.end_s>start+3.6e-6]
        side_ok=len(set(pr.montage)|set(test_runs.montage))==1
        with_start=ss.merge(rr[['run','start_s']],on='run',validate='many_to_one')
        test_sz=with_start[with_start.run.isin(test_runs.run) & (with_start.start_s+with_start.onset_s>=start-3.6e-6)]
        expected=bool(len(test_runs) and side_ok and len(test_sz))
        if pd.notna(getattr(row,'pers_last_run',np.nan)) and int(row.pers_last_run)!=kth_run: failed_period.append((pid,k,gap,'pers_last_run'))
        for name,val in [('pers_end_h',last_run_end/3600),('gap_anchor_h',anchor/3600),('test_start_h',start/3600)]:
            got=getattr(row,name,np.nan)
            if pd.isna(got) or abs(float(got)-val)>1e-7: failed_period.append((pid,k,gap,name))
        if expected:
            if int(row.test_first_run)!=int(test_runs.iloc[0]['run']): failed_period.append((pid,k,gap,'test_first_run'))
            offset=max(0.,start-float(test_runs.iloc[0].start_s))
            if abs(float(row.test_first_run_offset_s)-offset)>1e-3: failed_period.append((pid,k,gap,'test_first_run_offset_s'))
            if int(row.n_test_seizures)!=len(test_sz): failed_period.append((pid,k,gap,'n_test_seizures'))
    if str(row.eligible).lower() != str(expected).lower(): failed_period.append((pid,k,gap,'eligibility'))
check(not failed_period,'exact boundaries, seizure counts, and eligibility independently reconstructed')
# Donor candidates: same P_k montage, different fold, at least k seizures
cand={}
for pid,rr in runmap.items():
    ss=seizmap.get(pid,pd.DataFrame(columns=sz.columns))
    for k in [1,3,5]:
        if len(ss)>=k:
            pr=rr[rr.run<=int(ss.iloc[k-1]['run'])]
            if len(set(pr.montage))==1: cand[(pid,k)]=pr.iloc[0].montage
eligible_pairs=set(zip(periods.loc[truth(periods.eligible),'patient_id'],periods.loc[truth(periods.eligible),'k']))
check(not donors.duplicated(['patient_id','k','seed']).any(),'unique donor assignments')
check(set(zip(donors.patient_id,donors.k))==eligible_pairs,'donor rows cover exactly eligible patient/k pairs')
for d in donors.itertuples(index=False):
    pid=d.patient_id; k=int(d.k); q=d.donor_id
    pool={other for (other,kk),side in cand.items() if kk==k and other!=pid and side==cand.get((pid,k)) and foldmap[other]!=foldmap[pid]}
    if int(d.n_candidates)!=len(pool): failed_donor.append((pid,k,d.seed,'pool size'))
    if not isinstance(q,str) or not q.strip():
        missing_donor.append((pid,k,d.seed))
        if pool: failed_donor.append((pid,k,d.seed,'missing available donor'))
    elif q not in pool: failed_donor.append((pid,k,d.seed,'invalid donor'))
check(not failed_donor,'all donor selections and candidate counts valid')
check(not missing_donor,'no empty donor assignments')
ref_path=ROOT/'data_summary/people_left.csv'
if ref_path.exists():
    ref=pd.read_csv(ref_path)
    ref_id='patient' if 'patient' in ref.columns else 'patient_id'
    mismatches=[]
    for k,g in [(1,6),(3,6),(5,6),(3,12),(3,24)]:
        official=ref.set_index(ref_id)[f'k{k}_{g}h'].astype(str).str.lower().eq('true')
        generated=periods[(periods.k==k)&(periods.gap_h==g)].set_index('patient_id').eligible.astype(str).str.lower().eq('true')
        if set(official.index)!=set(generated.index) or not official.sort_index().equals(generated.sort_index()): mismatches.append((k,g))
    check(not mismatches,'official patient-level eligibility agreement (five configs)')
else: print('NOTE: official people_left.csv not present; independent reference comparison SKIPPED')
print('\nREAL ANNOTATION / SPLIT AUDIT')
for name,passed in counts.items(): print(('PASS' if passed else 'FAIL')+'  '+name)
if failed_period: print('PERIOD ERRORS (first 15):',failed_period[:15])
if failed_donor: print('DONOR ERRORS (first 15):',failed_donor[:15])
if missing_donor: print('MISSING DONORS (first 15):',missing_donor[:15])
for name in ['folds.csv','periods_k.csv','donors.csv']:
    p=ROOT/'splits_exact'/name
    print('SHA256',name,hashlib.sha256(p.read_bytes()).hexdigest())
print('\nNOT TESTED: model-consumed window manifests, tuning/cutoff provenance, actual QC masks, pilot overlap.')
if errors: sys.exit(f'FAILED: {len(errors)} checks')
print('PASS: annotation-derived real-data split/donor audit (not a full model-consumed leakage clearance)')
