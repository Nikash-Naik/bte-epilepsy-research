"""Exploratory retrospective finite-grid analysis of already saved predictions."""
import argparse,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from numba import njit,prange,set_num_threads
@njit(cache=True)
def score_one(s,p,c,inc,exc):
    i=0;last=-np.inf;det=np.zeros(len(inc),np.bool_);fa=0;neutral=0
    while i<len(s):
        if p[i]<c:i+=1;continue
        a=s[i]+1.;j=i+1
        while j<len(s) and s[j]-s[j-1]<=1.5 and p[j]>=c:j+=1
        b=s[j-1]+2.;i=j
        if a<last+300.-1e-9:continue
        last=b
        # Refractory means accepted gaps >=300 seconds; merge <90 is a no-op.
        while a<b:
            e=min(a+300.,b);hit=False
            for k in range(len(inc)):
                if a<inc[k,1]+60. and e>inc[k,0]-30.:hit=True;det[k]=True
            if not hit:
                ne=False
                for k in range(len(exc)):
                    if a<=exc[k,1] and e>=exc[k,0]:ne=True
                if ne:neutral+=1
                else:fa+=1
            a=e
    d=0;seen=0
    for k in range(len(inc)):
        if det[k]:
            d+=1
            if not inc[k,2]:seen+=1
    return d,fa,neutral,seen
@njit(parallel=True,cache=True)
def score_grid(s,p,cuts,inc,exc):
    out=np.zeros((len(cuts),4),np.int64)
    for t in prange(len(cuts)):
        d,f,z,h=score_one(s,p,cuts[t],inc,exc);out[t,0]=d;out[t,1]=f;out[t,2]=z;out[t,3]=h
    return out

def main():
    a=argparse.ArgumentParser();a.add_argument('--package',type=Path,required=True);a.add_argument('--scores',type=Path,required=True);a.add_argument('--audit',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();set_num_threads(4)
    sys.path.insert(0,str(args.package));import sweep as S
    out=args.out;out.mkdir(exist_ok=False,parents=True);ref,primary=S.load_reference();pr=primary.set_index('patient_id');audit=json.loads((args.audit/'audit_summary.json').read_text());actual=S.sha(args.scores)
    if actual!=audit['actual_sha256'] or not all(audit[x]==43 for x in ['count_matches','window_metric_matches','original_event_replay_passes']) or not audit['cohort_match'] or audit['rows']!=8754514:raise ValueError('Audit not tied to input')
    meta={'status':'retrospective exploratory finite grid, not prospective calibration','authorization':'Mentor requested sweep; user authorized execution in chat. No independent Sindhya approval obtained.','expected_sha256':S.SCORE_HASH,'actual_sha256':actual,'hash_match':actual==S.SCORE_HASH,'prior_numeric_audit':audit,'common_grid':S.GRID.tolist(),'shift_grid':S.SHIFTS.tolist(),'anchor_targets':[1,2,5],'grid_encoding':'calibrated_shift grid = 100 * original calibration target + logit shift; exact original cutoffs at grids 100, 200, 500','budgets':list(S.BUDGETS),'bootstrap':{'n':10000,'seed':0},'denominator':'recorded test hours (original A7)','comparison':'patient macro sensitivity and FAR; best sensitivity under shared budget; matched flag absolute gap <= min(0.25,0.1*budget). Test-selected descriptive only.','scorer':'compiled equivalent; replay historical points and compare sampled new cutoffs to frozen scorer'}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2));rec=pd.read_csv(S.F/'recordings_exact.csv');sz=pd.read_csv(S.F/'seizures.csv');sz=sz[sz.eventType.astype(str).str.startswith('sz')]
    rows=[];seen=set();nrows=0;checks=0;historic=0
    def process(pid,g):
        nonlocal nrows,checks,historic
        if pid in seen:raise ValueError('noncontiguous patient')
        seen.add(pid);nrows+=len(g);prep=S.prepare(pid,pr.loc[pid],g,rec,sz);sm,tag,hours,usable=prep;old=ref[ref.patient_id==pid];nsz=int(old.n_seizures.iloc[0]);dropped=int(old.n_seizures_fully_dropped.iloc[0]);chunk=[]
        for v in S.VARS:
            policies=[v]+(['threshold_only'] if v=='generic' else [])
            req=[('common_threshold',v,float(c),float(c),None) for c in S.GRID]
            for policy in policies:
                ov=old[old.variant==policy]
                for target in (1,2,5):
                    anchor=float(ov[ov.target_fa_per_24h==target].cutoff.iloc[0]);req.extend(('calibrated_shift',policy,float(100*target+x),S.shifted_cutoff(anchor,x),None) for x in S.SHIFTS)
                req.extend(('replay',policy,float(r.target_fa_per_24h),float(r.cutoff),r) for r in ov.itertuples(index=False))
            cuts,inds=np.unique(np.array([r[3] for r in req]),return_inverse=True);counts=np.zeros((len(cuts),4),np.int64)
            for run,(s,p) in sm[v].items():
                zs=tag.get(run,[]);inc=np.array([(z.onset,z.offset,float(z.fully_dropped)) for z in zs if not z.straddles_start],float).reshape(-1,3);exc=np.array([(z.onset,z.offset) for z in zs if z.straddles_start],float).reshape(-1,2);counts+=score_grid(s,p,cuts,inc,exc)
            for r,i in zip(req,inds):
                mode,policy,x,c,rr=r;d,f,z,ds=map(int,counts[i]);
                if mode=='replay':
                    if (d,f,z)!=(rr.n_detected,rr.n_false_alarms,rr.n_neutral_straddle_alarms) or not np.isclose(hours,rr.test_hours,rtol=0,atol=1e-8) or not np.isclose(usable,rr.usable_test_hours,rtol=0,atol=1e-8):raise ValueError(f'compiled replay failed {pid} {policy} {x}')
                    historic+=1;continue
                if (mode=='common_threshold' and x in (0.,.25,.5,.75,1.,1.000001)) or (mode=='calibrated_shift' and x in (99.,101.,499.,501.)):
                    py=S.score(*prep,v,c)
                    if (d,f,z)!=(py['n_detected'],py['n_false_alarms'],py['n_neutral_straddle_alarms']):raise ValueError(f'compiled crosscheck failed {pid} {v} {c}')
                    checks+=1
                chunk.append(dict(patient_id=pid,mode=mode,variant=policy,grid=x,cutoff=c,n_seizures=nsz,n_seizures_fully_dropped=dropped,n_detected=d,n_false_alarms=f,n_neutral_straddle_alarms=z,sensitivity=d/nsz,sensitivity_seen_only=ds/(nsz-dropped) if nsz>dropped else np.nan,test_hours=hours,usable_test_hours=usable,fa_per_24h=24*f/hours,fa_per_24h_usable=24*f/usable))
        rows.extend(chunk);pd.DataFrame(chunk).to_csv(out/f'{pid}.csv.gz',index=False,compression='gzip');print(pid,len(g),'complete; historical',historic,'crosschecks',checks,flush=True)
    carry=None
    for ch in pd.read_csv(args.scores,compression='gzip',chunksize=250000,float_precision='round_trip'):
        if list(ch.columns)!=S.R.SCORES_HEADER:raise ValueError('score header mismatch')
        if carry is not None:ch=pd.concat([carry,ch],ignore_index=True)
        ix=np.flatnonzero(ch.patient_id.to_numpy()!=ch.patient_id.iloc[-1])
        if len(ix):
            end=ix[-1]+1
            for pid,g in ch.iloc[:end].groupby('patient_id',sort=False):process(pid,g)
            carry=ch.iloc[end:].copy()
        else:carry=ch
    if carry is not None:process(carry.patient_id.iloc[0],carry)
    if seen!=set(pr.index) or nrows!=8754514 or historic!=774:raise ValueError('incomplete evaluation')
    d=pd.DataFrame(rows);d.to_csv(out/'patient_sweep.csv.gz',index=False,compression='gzip');print('sweep completed',len(d),'rows; summarizing',flush=True)
    curves,budgets=S.summarize(d);curves.to_csv(out/'curve_points.csv',index=False);budgets.to_csv(out/'shared_budget_comparisons.csv',index=False);S.plot(curves,budgets,ref,out)
    meta.update({'n_patients':len(seen),'score_rows':nrows,'historical_replay_rows':historic,'new_cutoff_reference_crosschecks':checks,'sweep_rows':len(d),'completed':True});(out/'manifest.json').write_text(json.dumps(meta,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
