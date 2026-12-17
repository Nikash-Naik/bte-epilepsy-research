"""Figure 7: retrospective finite-grid sweep, using frozen A7 event scorer.
No training; no clinical threshold recommendation. See README for approval gate.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
F=HERE/'frozen'
sys.path.insert(0,str(F))
import a7_primary_events_runner_DRAFT as R
from event_scorer import RunWindows, Seizure, smooth_run, alarms_from_smoothed, score_alarm_events
VARS=R.PK_COLUMNS
POLICIES=R.VARIANT_COLUMNS
BUDGETS=(.25,.5,1,2,5,10)
GRID=np.unique(np.r_[np.linspace(0,1,401), .0001,.001,.005,.995,.999,.9999,1.000001])
# One common shift applied to the frozen patient/fold-specific threshold at target 2.
SHIFTS=np.r_[-30.,np.linspace(-12,12,241),30.]
SCORE_HASH=R.EXPECTED_SHA256['scores']
EVENT_HASH='ee80a0361a43fa175fd99900e0d0c2c7536d5ce0efa39aa1ab892f47b7f814f4'


def sha(p): return R.file_sha(Path(p))


def verify_frozen():
    for line in (HERE/'frozen_sha256.txt').read_text().splitlines():
        h,p=line.split(maxsplit=1)
        if sha(HERE/p)!=h: raise ValueError(f'Frozen file changed: {p}')
    if sha(F/'events.csv')!=EVENT_HASH or sha(F/'periods_k.csv')!=R.EXPECTED_SHA256['periods']:
        raise ValueError('Original A7 pin mismatch')


def load_reference():
    verify_frozen()
    ev=pd.read_csv(F/'events.csv',float_precision='round_trip')
    primary=R.require_primary(pd.read_csv(F/'periods_k.csv'))
    if len(ev)!=774 or ev.duplicated(['patient_id','variant','target_fa_per_24h']).any(): raise ValueError('Bad reference event rows')
    expected=pd.MultiIndex.from_product([sorted(primary.patient_id),POLICIES,R.TARGETS])
    actual=pd.MultiIndex.from_frame(ev[['patient_id','variant','target_fa_per_24h']])
    if len(expected.difference(actual)): raise ValueError('Incomplete reference')
    return ev,primary


def shifted_cutoff(anchor,shift):
    if shift==-30.: return 0.
    if shift==30.: return 1.000001
    if shift==0: return float(anchor)
    a=np.clip(anchor,1e-12,1-1e-12)
    return float(1/(1+np.exp(-(np.log(a/(1-a))+shift))))


def prepare(pid,prow,rows,rec,sz):
    bounds,hours,base_sz,_=R.build_patient_metadata(pid,prow,rec,sz)
    if rows.empty or rows.duplicated(['run','start_s']).any(): raise ValueError(f'{pid}: missing/duplicate windows')
    if not set(rows.run).issubset(bounds): raise ValueError(f'{pid}: out-of-test run')
    sm={v:{} for v in VARS}; union={}; usable=0.
    for run,g in rows.groupby('run'):
        g=g.sort_values('start_s'); starts=g.start_s.to_numpy(float); lo,hi=bounds[run]
        if (starts<lo-.01).any() or (starts+2>hi+.01).any(): raise ValueError(f'{pid}: out-of-test window')
        ints,seconds=R.score_union_intervals(starts,lo,hi); union[str(run)]=ints; usable+=seconds/3600
        for v in VARS: sm[v][str(run)]=smooth_run(RunWindows(starts,g[v].to_numpy(float)))
    tagged={run:[Seizure(z.onset,z.offset,straddles_start=z.straddles_start,fully_dropped=(not R.overlap_with_intervals(max(z.onset,bounds[int(run)][0]),z.offset,union.get(run,np.empty((0,2)))) if not z.straddles_start else False)) for z in zs] for run,zs in base_sz.items()}
    return sm,tagged,hours,usable


def score(sm,tagged,hours,usable,var,cutoff):
    col='generic' if var=='threshold_only' else var
    alarms={r:alarms_from_smoothed(s,p,float(cutoff)) for r,(s,p) in sm[col].items()}
    return score_alarm_events(alarms,tagged,test_hours=hours,usable_test_hours=usable)


def replay_one(pid,ref,prepared):
    for row in ref.itertuples(index=False):
        got=score(*prepared,row.variant,row.cutoff)
        for key in ('n_seizures','n_seizures_fully_dropped','n_detected','n_false_alarms','n_neutral_straddle_alarms','test_hours','usable_test_hours','sensitivity','fa_per_24h'):
            if not np.isclose(got[key],getattr(row,key),rtol=0,atol=1e-8):
                raise ValueError(f'Replay mismatch {pid} {row.variant} target {row.target_fa_per_24h}: {key} {got[key]} != {getattr(row,key)}')


def best(s,f,budget):
    ix=np.flatnonzero(f<=budget+1e-12)
    if not len(ix): raise ValueError('No feasible point; zero-alarm endpoint required')
    return min(ix,key=lambda i:(-s[i],f[i],-i))


def summarize(d,nboot=10000,seed=0):
    """Paired patient macro means. Choose maximum sensitivity under shared cap.
    Reselect each model's point in each paired bootstrap, not per patient.
    """
    if d.duplicated(['mode','variant','patient_id','grid']).any(): raise ValueError('Duplicate sweep')
    ids=sorted(d.patient_id.unique()); n=len(ids)
    w=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=nboot)/n
    allcurves=[]; results=[]
    for mode,q in d.groupby('mode'):
        arr={}; grids=sorted(q.grid.unique())
        for var,part in q.groupby('variant'):
            s=part.pivot(index='patient_id',columns='grid',values='sensitivity').reindex(index=ids,columns=grids).to_numpy()
            f=part.pivot(index='patient_id',columns='grid',values='fa_per_24h').reindex(index=ids,columns=grids).to_numpy()
            if not np.isfinite(s).all() or not np.isfinite(f).all(): raise ValueError('Incomplete sweep')
            arr[var]=(s,f)
        # Preserve historical donor control definition: mean of the two seeds at each shared grid point.
        arr['other_patient']=tuple((a+b)/2 for a,b in zip(arr['other_patient_s0'],arr['other_patient_s1']))
        means={v:(s.mean(0),f.mean(0)) for v,(s,f) in arr.items()}
        for v,(s,f) in means.items():
            for i,g in enumerate(grids): allcurves.append(dict(mode=mode,variant=v,grid=g,sensitivity=s[i],achieved_far=f[i]))
        # Compute bootstraps per contrast rather than storing all models' matrices simultaneously.
        base='threshold_only' if mode=='calibrated_shift' else 'generic'
        base_s,base_f=arr[base]; bs,bf=w@base_s,w@base_f
        for v,(s,f) in arr.items():
            if v in ('other_patient_s0','other_patient_s1'): continue
            vs,vf=w@s,w@f
            for budget in BUDGETS:
                m,rate=means[v]; bm,br=means[base]
                i,j=best(m,rate,budget),best(bm,br,budget)
                sv=np.where(vf<=budget+1e-12,vs,-np.inf).max(1)
                sb=np.where(bf<=budget+1e-12,bs,-np.inf).max(1)
                delta=sv-sb
                if not np.isfinite(delta).all(): raise ValueError('Missing bootstrap zero-alarm endpoint')
                lo,hi=np.quantile(delta,[.025,.975]); gap=rate[i]-br[j]
                # Illustrative tolerance, must be approved before execution. No interpolation.
                tol=min(.25,.1*budget)
                results.append(dict(mode=mode,variant=v,comparator=base,budget=budget,n=n,grid=grids[i],comparator_grid=grids[j],sensitivity=m[i],comparator_sensitivity=bm[j],achieved_far=rate[i],comparator_far=br[j],far_gap=gap,matched_within_tolerance=abs(gap)<=tol,tolerance=tol,delta_sensitivity=m[i]-bm[j],delta_ci_low=lo,delta_ci_high=hi,n_boot=nboot))
    return pd.DataFrame(allcurves),pd.DataFrame(results)


def plot(curves,budgets,ref,out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'generic':'Generic','personalized':'Personalized','threshold_only':'Threshold-only','background_only':'Background-only','other_patient':'Other-patient (mean of seeds)'}
    for mode,part in curves.groupby('mode'):
        fig,ax=plt.subplots(figsize=(8.5,5.4))
        for v,name in names.items():
            q=part[part.variant==v].sort_values(['achieved_far','sensitivity'],ascending=[True,False]);
            if q.empty: continue
            # Only attainable points; frontier steps indicate best sensitivity under each observed cap.
            frontier=q[q.sensitivity>q.sensitivity.cummax().shift(fill_value=-1)]
            line,=ax.step(frontier.achieved_far,100*frontier.sensitivity,where='post',label=name,lw=1.6)
            ax.scatter(q.achieved_far,100*q.sensitivity,s=5,alpha=.15,color=line.get_color())
            b=budgets[(budgets['mode']==mode)&(budgets.variant==v)]
            ax.scatter(b.achieved_far,100*b.sensitivity,s=25,marker='o',facecolors='none',edgecolors=line.get_color())
            # Outline historical operating points only in policy panel: calibrated thresholds need not lie on common-threshold curve.
            if mode=='calibrated_shift':
                old=ref[ref.variant==v] if v!='other_patient' else ref[ref.variant.isin(['other_patient_s0','other_patient_s1'])]
                old=old.groupby('target_fa_per_24h')[['sensitivity','fa_per_24h']].mean()
                ax.scatter(old.fa_per_24h,100*old.sensitivity,marker='x',s=35,color=line.get_color())
        ax.set(xlabel='Mean false alarms per 24 recorded hours',ylabel='Mean event sensitivity (%)',xlim=(-.1,10.3),ylim=(-2,102),title='Retrospective event-level threshold sweep')
        ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.15); ax.legend(frameon=False,fontsize=9,loc='best')
        fig.tight_layout(); fig.savefig(out/f'figure7_{mode}.png',dpi=300); fig.savefig(out/f'figure7_{mode}.svg'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--scores',type=Path); p.add_argument('--approval',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--preflight-only',action='store_true'); a=p.parse_args()
    ref,primary=load_reference(); a.out.mkdir(parents=True,exist_ok=False)
    old=ref.groupby(['variant','target_fa_per_24h'])[['sensitivity','fa_per_24h']].mean().reset_index(); old.to_csv(a.out/'original_operating_points.csv',index=False)
    counts=ref.groupby('patient_id').first()[['n_seizures','test_hours','usable_test_hours']].sum().to_dict()
    print('Reference verified:',len(primary),'patients;',counts,flush=True)
    if a.preflight_only: return
    if not a.approval or not a.scores: raise ValueError('Need original scores and approved protocol record; see README')
    auth=json.loads(a.approval.read_text())
    if not auth.get('approved_by') or not auth.get('protocol_reference') or auth.get('allow_retrospective_test_sweep') is not True or auth.get('score_sha256')!=SCORE_HASH or auth.get('sweep_sha256')!=sha(__file__): raise ValueError('Missing explicit approval / pinned analysis and score hashes')
    if sha(a.scores)!=SCORE_HASH: raise ValueError('Original score hash mismatch; do not bypass. Ask team to verify original file.')
    scores=pd.read_csv(a.scores,compression='gzip',float_precision='round_trip',low_memory=False)
    if list(scores.columns)!=R.SCORES_HEADER or len(scores)!=8754514 or set(scores.patient_id)!=set(primary.patient_id): raise ValueError('Frozen score grid mismatch')
    if not np.isfinite(scores[['run','start_s',*VARS]].to_numpy()).all() or not (scores.run==np.floor(scores.run)).all() or not scores.label.isin([0,1]).all() or not scores[list(VARS)].apply(lambda s:s.between(0,1)).all().all(): raise ValueError('Invalid score values')
    rec=pd.read_csv(F/'recordings_exact.csv'); sz=pd.read_csv(F/'seizures.csv'); sz=sz[sz.eventType.astype(str).str.startswith('sz')]
    groups=scores.groupby('patient_id',sort=False); prim=primary.set_index('patient_id')
    # Replay all original operating points before any new threshold scoring.
    for pid in sorted(prim.index):
        prepared=prepare(pid,prim.loc[pid],groups.get_group(pid),rec,sz); replay_one(pid,ref[ref.patient_id==pid],prepared)
        print(f'{pid}: original replay passed',flush=True)
    (a.out/'replay_pass.json').write_text(json.dumps({'patients':43,'rows':774,'counts':counts,'score_sha256':SCORE_HASH},indent=2))
    rows=[]
    for pid in sorted(prim.index):
        prepared=prepare(pid,prim.loc[pid],groups.get_group(pid),rec,sz); cache={}
        def add(mode,v,g,c):
            key=('generic' if v=='threshold_only' else v,float(c))
            if key not in cache: cache[key]=score(*prepared,v,c)
            rows.append(dict(patient_id=pid,mode=mode,variant=v,grid=g,cutoff=c,**cache[key]))
        for v in VARS:
            for c in GRID: add('common_threshold',v,c,c)
        anchors=ref[(ref.patient_id==pid)&(ref.target_fa_per_24h==2)].set_index('variant').cutoff
        for v in POLICIES:
            for g in SHIFTS: add('calibrated_shift',v,g,shifted_cutoff(anchors[v],g))
        print(f'{pid}: new sweep complete',flush=True)
    d=pd.DataFrame(rows); d.to_csv(a.out/'patient_sweep.csv.gz',index=False,compression='gzip'); curves,budgets=summarize(d)
    curves.to_csv(a.out/'curve_points.csv',index=False); budgets.to_csv(a.out/'shared_budget_comparisons.csv',index=False); plot(curves,budgets,ref,a.out)
    (a.out/'manifest.json').write_text(json.dumps({'status':'exploratory retrospective finite grid; not prospective calibration','approved_by':auth['approved_by'],'protocol_reference':auth['protocol_reference'],'score_sha256':SCORE_HASH,'sweep_sha256':sha(__file__),'common_grid':GRID.tolist(),'shift_grid':SHIFTS.tolist(),'budgets':BUDGETS,'bootstrap':{'n':10000,'seed':0},'denominator':'original recorded test hours, including QC gaps; usable hours secondary','matching':'same cap; flag achieved rates within min(0.25, 10% of cap); no exact equality assumed'},indent=2))

if __name__=='__main__': main()
