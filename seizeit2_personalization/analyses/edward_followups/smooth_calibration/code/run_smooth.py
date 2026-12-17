#!/usr/bin/env python3
"""Post hoc SeizeIT2 k=3/g=6 calibration study. No changes to frozen repository.
Run --mode check first; review PROTOCOL.md with team before --mode run.
"""
import argparse
import hashlib
import importlib.metadata as im
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from smooth_tail import fit_tail

MIN_H = 1.0
MAX_H = 6.0
TARGETS = (1, 2, 5)
EPS = 1e-6
TOL = 1e-8
SEED = 0
NBOOT = 10000


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def fail(msg):
    raise RuntimeError(msg)


def ordered(df):
    return df.sort_values(['run', 'start_s'])


def union_increment(df):
    """Incremental contribution of each 2s window to interval union, by run."""
    if df.empty:
        return np.array([], dtype=float)
    st = df.start_s.to_numpy(float)
    run = df.run.to_numpy()
    change = np.r_[True, run[1:] != run[:-1]]
    delta = np.r_[2., np.diff(st)]
    if np.any((~change) & (delta <= 0)):
        fail('Duplicate or unsorted window starts')
    return np.where(change, 2., np.minimum(2., delta))


def hours(df):
    return float(union_increment(ordered(df)).sum()/3600)


def take_early(df, seconds):
    df = ordered(df)
    n = np.searchsorted(np.cumsum(union_increment(df)), seconds+EPS, side='right')
    return df.iloc[:n].copy()


def take_late(df, seconds):
    # Reverse in time; the reverse increment is identical to the union of
    # the corresponding suffix, and respects recording boundaries.
    df = ordered(df)
    st = df.start_s.to_numpy(float)[::-1]
    run = df.run.to_numpy()[::-1]
    change = np.r_[True, run[1:] != run[:-1]] if len(df) else np.array([], bool)
    inc = np.where(change, 2., np.minimum(2., np.r_[2., -np.diff(st)])) if len(df) else np.array([])
    n = np.searchsorted(np.cumsum(inc), seconds+EPS, side='right')
    return df.iloc[len(df)-n:].copy()


def mask_all_seizures(d, pid, df):
    keep = np.ones(len(df), bool)
    for z in d.sz[d.sz.patient_id == pid].itertuples():
        keep &= ~((df.run == z.run) & (df.start_s < z.onset_s+z.duration_s+60)
                  & (df.start_s+2 > z.onset_s-60)).to_numpy()
    return df[keep & (df.label == 0).to_numpy()]


def match(bg, later):
    """Same-duration early vs late background (within 2s); no test scores."""
    duration = min(hours(bg), hours(later), MAX_H)*3600
    b = take_late(bg, duration)
    c = take_late(later, duration)
    if min(hours(b), hours(c)) < MIN_H-EPS:
        return None, None
    if abs(hours(b)-hours(c))*3600 > 2+EPS:
        fail('Duration matching failed')
    return b, c


def split_patient(d, pid, P):
    f = d.features(pid)
    per = d.period(pid, 3, 6)
    bg, seiz = P.patient_data(d, pid, 3, per, f)
    t = ordered(P.test_windows(d, pid, per, f))
    pend = float(per.pers_end_h)*3600
    tstart = float(per.test_start_h)*3600
    # A7 original training background retains original masking. For new
    # calibration segments mask ALL annotated seizures +/-60 s symmetrically.
    cal_bg = mask_all_seizures(d, pid, bg)
    gap = mask_all_seizures(d, pid, f[(f.abs_s >= pend-EPS) & (f.abs_s+2 <= tstart+EPS)])
    b,c = match(cal_bg, gap)
    # D: Reserve a late pre-test suffix in P, strictly after the third seizure.
    # Cut at max(P end - 6h, last selected seizure end + 60s). Train only
    # on earlier background; drop any 2s window crossing boundary.
    last_sz_end = max(float(s.abs_s.max())+2 for s in seiz)
    z = d.sz[(d.sz.patient_id == pid) & (d.sz.seizure_no <= 3)]
    rec = d.rec[d.rec.patient_id == pid].set_index('run').run_start_s
    last_sz_end = max(last_sz_end, float((z.run.map(rec)+z.onset_s+z.duration_s).max()))
    cut = max(pend-MAX_H*3600, last_sz_end+60)
    train_bg = bg[bg.abs_s+2 <= cut+EPS]
    held = cal_bg[cal_bg.abs_s >= cut-EPS]
    early = cal_bg[cal_bg.abs_s+2 <= cut+EPS]
    e, dd = match(early, held)
    if not len(train_bg):
        e,dd = None,None
    # Verify actual chronological isolation including overlapping windows.
    if b is not None:
        assert c.abs_s.min() >= pend-EPS and (c.abs_s+2).max() <= tstart+EPS
        assert (b.abs_s+2).max() <= pend+EPS
    if dd is not None:
        assert (train_bg.abs_s+2).max() <= cut+EPS
        assert dd.abs_s.min() >= cut-EPS and (dd.abs_s+2).max() <= pend+EPS
        assert all((s.abs_s+2).max() <= cut+EPS for s in seiz)
    plan = dict(patient_id=pid,fold=d.fold_of[pid],full_background_h=hours(bg),gap_h=hours(gap),
                B_h=hours(b) if b is not None else 0.,C_h=hours(c) if c is not None else 0.,
                D_h=hours(dd) if dd is not None else 0.,E_h=hours(e) if e is not None else 0.,
                D_training_background_h=hours(train_bg),D_boundary_s=cut,
                n_test_windows=len(t),test_start_s=tstart,personalization_end_s=pend)
    return plan,bg,seiz,t,b,c,train_bg,dd,e


def runs(df, prob, E):
    a = df[['run','start_s']].copy().assign(score=np.asarray(prob,float))
    if not np.isfinite(a.score).all() or not a.score.between(0,1).all():
        fail('Nonfinite/out-of-range probabilities')
    return {str(int(r)): E.RunWindows(g.start_s.to_numpy(float),g.score.to_numpy(float))
            for r,g in a.sort_values(['run','start_s']).groupby('run')}


def calibration(cal, prob, source, E, C):
    rw = runs(cal, prob, E)
    h = hours(cal)
    caps = {r: math.floor(r*h/24+1e-12) for r in TARGETS}
    result = {}
    zero = [r for r in TARGETS if caps[r]==0]
    # Exact shortcut: any threshold <= maximum smoothed score creates >=1
    # alarm (first episode in a run is accepted). The minimum zero-alarm
    # threshold is therefore nextafter(max, +inf), no grid approximation.
    if zero:
        m = max(float(sm.max()) for st,sm in (E.smooth_run(x) for x in rw.values()) if len(sm))
        cutoff = float(np.nextafter(m,np.inf))
        if cutoff > 1:
            fail('No zero-alarm cutoff <=1; team review needed')
        count = sum(len(E.alarms_for_run(w,cutoff)) for w in rw.values())
        if count != 0:
            fail('Zero-cap shortcut failed scorer check')
        for r in zero:
            result[r]=(cutoff,0,h,caps[r])
    pos = tuple(r for r in TARGETS if caps[r]>0)
    if pos:
        for x in C.calibrate_thresholds(rw,calibration_hours=h,cutoff_source=source,targets=pos,engine='numba'):
            result[x.target_fa_per_24h]=(x.cutoff,x.calibration_alarm_count,h,caps[x.target_fa_per_24h])
    return result


def test_metadata(d,pid,t,runner,E):
    bounds, th, szs, _ = runner.build_patient_metadata(pid,d.period(pid,3,6),d.rec,d.sz)
    union = {}; usable=0.
    for r,g in t.groupby('run'):
        lo,hi = bounds[int(r)]
        if ((g.start_s < lo-.01) | (g.start_s+2 > hi+.01)).any():
            fail(f'{pid}: test windows outside bounds')
        u,sec=runner.score_union_intervals(g.start_s.to_numpy(float),lo,hi)
        union[str(int(r))]=u; usable+=sec
    tagged={r:[E.Seizure(s.onset,s.offset,straddles_start=s.straddles_start,
                fully_dropped=(not runner.overlap_with_intervals(max(s.onset,bounds[int(r)][0]),s.offset,union.get(r,np.empty((0,2)))) if not s.straddles_start else False))
               for s in ss] for r,ss in szs.items()}
    return th,usable/3600,tagged


def atomic_csv(df,p):
    tmp=p.with_suffix(p.suffix+'.tmp'); df.to_csv(tmp,index=False); tmp.replace(p)


def summarize(rows,out):
    summary=[]; contrasts=[]
    for (variant,condition,target),g in rows.groupby(['variant','condition','target_fa_per_24h']):
        summary.append(dict(variant=variant,condition=condition,target=target,n=len(g),
            sensitivity=g.sensitivity.mean(),fa_per_24h=g.fa_per_24h.mean(),
            median_fa=g.fa_per_24h.median(),mean_overshoot=(g.fa_per_24h-target).mean(),
            proportion_meeting_target=(g.fa_per_24h<=target+EPS).mean(),
            mean_calibration_h=g.calibration_hours.mean(),zero_cap_fraction=(g.cap==0).mean()))
    for variant in rows.variant.unique():
        for a,b in [('C_gap','B_short_in_sample'),('C_gap','A_original'),('D_heldout_P','E_reduced_in_sample'),('D_heldout_P','A_original')]:
            for target in TARGETS:
                x=rows[(rows.variant==variant)&(rows.target_fa_per_24h==target)]
                p=x[x.condition==a].merge(x[x.condition==b],on='patient_id',suffixes=('_a','_b'))
                if p.empty: continue
                p=p.sort_values('patient_id'); n=len(p)
                ix=np.random.default_rng(SEED).integers(0,n,size=(NBOOT,n))
                for m in ['fa_per_24h','sensitivity']:
                    diff=(p[m+'_a']-p[m+'_b']).to_numpy()
                    lo,hi=np.percentile(diff[ix].mean(axis=1),[2.5,97.5])
                    contrasts.append(dict(variant=variant,condition_a=a,condition_b=b,target=target,metric=m,n=n,
                        mean_a=p[m+'_a'].mean(),mean_b=p[m+'_b'].mean(),mean_difference=diff.mean(),ci_low=lo,ci_high=hi))
    atomic_csv(pd.DataFrame(summary),out/'summary.csv')
    atomic_csv(pd.DataFrame(contrasts),out/'paired_contrasts.csv')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True,help='Contains features/, background_subsample/, scores_primary_k3_g6.csv.gz')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--mode',choices=['check','run'],default='check')
    ap.add_argument('--smoke',action='store_true',help='Run first eligible primary patient for engineering verification only')
    ap.add_argument('--approve-posthoc',action='store_true',help='Confirm team review of protocol before opening new outcomes')
    args=ap.parse_args(); root=args.repo.resolve(); data=args.data.resolve(); out=args.out.resolve()
    if args.mode=='run' and not args.approve_posthoc: fail('Review PROTOCOL.md with team, then pass --approve-posthoc')
    if out.exists(): fail(f'Output already exists: {out}; choose a new directory to prevent overwriting')
    for path in [root/'seizeit2_personalization/code',root/'src',root/'scripts']:
        sys.path.insert(0,str(path))
    # src/personalize.py is a different implementation; explicitly load the
    # original LightGBM file under a distinct module name.
    import importlib.util
    spec=importlib.util.spec_from_file_location('frozen_lightgbm',root/'seizeit2_personalization/code/personalize.py')
    P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    import event_scorer as E
    import threshold_calibration as C
    import a7_primary_events_runner_DRAFT as runner
    sr=root/'seizeit2_personalization'; splits=sr/'splits_exact'; rec=sr/'data_summary/recordings_exact.csv'; sz=sr/'data_summary/seizures.csv'
    bgdir=data/'background_subsample'; feats=[data/'features']; ref=data/'scores_primary_k3_g6.csv.gz'
    original=sr/'results_a7_v1.1/events.csv'; meta=sr/'results_v1.1/scores_primary_k3_g6_meta.json'
    pins=sr/'validation/event_inputs_sha256.json'
    d=P.Data(feats,bgdir,splits,rec,sz)
    d.sz=d.sz[d.sz.eventType.astype(str).str.startswith('sz')].copy()
    d.sz['seizure_no']=d.sz.groupby('patient_id').cumcount()+1
    ids=sorted(P.primary_ids(d)); allids=sorted(d.fold_of)
    if len(ids)!=43 or len(allids)!=125: fail('Wrong frozen cohort size')
    for f in range(5):
        if sum(x==f for x in d.fold_of.values())!=25: fail('Wrong fold size')
    m=json.loads(meta.read_text())
    assert m['patients']==ids and m['strict'] is False and m['montage'] is True and m['overlap_rule']=='earliest'
    assert m['lgb_params']==P.LGB_PARAMS and all(float(x)==1 for x in m['w_by_fold'].values())
    # Full features only needed for primary 43; subsamples for all 125.
    required=[feats[0]/f'{p}.parquet' for p in ids]+[bgdir/f'{p}.parquet' for p in allids]+[ref,original,meta,pins,rec,sz,splits/'periods_k.csv',splits/'folds.csv']
    missing=[str(p) for p in required if not p.is_file()]
    if missing: fail('Missing files:\n'+'\n'.join(missing))
    hash_ref=sha(ref); allowed=[v for k,v in json.loads(pins.read_text()).items() if 'scores_primary_k3_g6.csv.gz' in k and isinstance(v,str)]
    if hash_ref not in allowed: fail(f'Original score SHA256 not pinned: {hash_ref}')
    print('Input score hash verified. Checking eligibility without outcomes...',flush=True)
    out.mkdir(parents=True); manifest={'posthoc':True,'min_calibration_h':MIN_H,'max_calibration_h':MAX_H,'seed':SEED,'bootstrap':NBOOT,'reference_sha256':hash_ref,'source_hashes':{},'inputs':{},'versions':{}}
    for p in [Path(__file__),Path(__file__).with_name("smooth_tail.py"),Path(__file__).with_name("summarize_smooth.py"),Path(__file__).with_name("PROTOCOL.md"),Path(__file__).with_name("previous_per_patient.csv"),Path(__file__).with_name("previous_manifest.json"),Path(__file__).with_name("previous_eligibility.csv"),root/'seizeit2_personalization/code/personalize.py',root/'src/event_scorer.py',root/'src/alarm_postprocessing.py',root/'src/threshold_calibration.py',root/'scripts/a7_primary_events_runner_DRAFT.py']:
        manifest['source_hashes'][str(p)]=sha(p)
    for p in required:
        manifest['inputs'][str(p)]=hash_ref if p==ref else sha(p)
    # The previous run's input manifest is mandatory: verify every exact input.
    prior_manifest=json.loads(Path(__file__).with_name('previous_manifest.json').read_text())
    for f,digest in manifest['inputs'].items():
        path=Path(f)
        rel=path.relative_to(data) if path.is_relative_to(data) else path.relative_to(root)
        prefix='/data/' if path.is_relative_to(data) else '/bte-epilepsy-research-main/'
        old=[v for k,v in prior_manifest['inputs'].items() if k.endswith(prefix+rel.as_posix())]
        if len(old)!=1 or old[0]!=digest: fail(f'Input differs from prior held-out run: {path}')
    for name in ['numpy','pandas','pyarrow','lightgbm','numba','scikit-learn','scipy']:
        manifest['versions'][name]=im.version(name)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    plans=[]
    for pid in ids:
        plan,*_=split_patient(d,pid,P); plans.append(plan)
        print(pid,'gap',round(plan['C_h'],2),'heldout P',round(plan['D_h'],2),flush=True)
    plan_df=pd.DataFrame(plans)
    prev_plan=pd.read_csv(Path(__file__).with_name('previous_eligibility.csv')).sort_values('patient_id').reset_index(drop=True)
    for k in plan_df.columns:
        if k=='patient_id': assert plan_df[k].tolist()==prev_plan[k].tolist()
        else: assert np.allclose(plan_df[k],prev_plan[k],rtol=0,atol=1e-6), f'Prior eligibility mismatch: {k}'
    plan_df['long_A_eligible']=plan_df.full_background_h>=24
    atomic_csv(plan_df,out/'eligibility.csv')
    print('Long A cohort:',plan_df.long_A_eligible.sum(),'/43')
    print(f"Gap pair eligible: {(plan_df.C_h>0).sum()}/43; heldout P pair eligible: {(plan_df.D_h>0).sum()}/43",flush=True)
    if args.mode=='check': return
    if args.smoke:
        # Prefer a patient eligible for both pairs. Fixed rule, no outcomes.
        both=plan_df[(plan_df.C_h>0)&(plan_df.D_h>0)&(plan_df.long_A_eligible)].patient_id.tolist()
        if not both: fail('No patient eligible for both pairs and long-A comparison')
        ids=both[:1]
    # Partition the official scores once, keeping memory bounded.
    refs=out/'reference_partitions'; refs.mkdir()
    use=['patient_id','run','start_s','label','generic','personalized']
    for chunk in pd.read_csv(ref,usecols=use,chunksize=250000,float_precision="round_trip"):
        for pid,g in chunk[chunk.patient_id.isin(ids)].groupby('patient_id'):
            path=refs/f'{pid}.csv'; g.to_csv(path,mode='a',header=not path.exists(),index=False,float_format='%.17g')
    orig=pd.read_csv(original,float_precision="round_trip"); gen=P.Generic(d,False,True)
    results=[]; audits=[]; diagnostics=[]; knots=[]
    previous=pd.read_csv(Path(__file__).with_name('previous_per_patient.csv'),float_precision='round_trip')
    assert not previous.duplicated(['patient_id','variant','condition','target_fa_per_24h']).any()
    def predict(model,frame,pid):
        return model.predict_proba(P.matrix(frame,d.montage[pid],True))[:,1]
    for fold in sorted({d.fold_of[p] for p in ids}):
        train=[p for p in d.fold_of if d.fold_of[p]!=fold]
        assert len(train)==100
        gx,gy,gw=gen.training(train); gm=P.fit(gx,gy,gw)
        for pid in [p for p in ids if d.fold_of[p]==fold]:
            print('FITTING',pid,flush=True)
            assert pid not in train
            plan,bg,seiz,t,b,c,train_bg,dd,e=split_patient(d,pid,P)
            px,py,pw=P.patient_set(bg,seiz,1.,d.montage[pid],True)
            pm=P.personalized_model(gx,gy,gw,px,py,pw)
            reference=ordered(pd.read_csv(refs/f'{pid}.csv',float_precision='round_trip')).reset_index(drop=True)
            t=t.reset_index(drop=True)
            if not np.array_equal(t[['run','start_s','label']].to_numpy(),reference[['run','start_s','label']].to_numpy()): fail(f'{pid}: original test window keys differ')
            th,uh,tagged=test_metadata(d,pid,t,runner,E)
            def evaluate(variant,condition,model,test_prob,cal):
                rw=runs(t,test_prob,E)
                h=hours(cal); cal_prob=predict(model,cal,pid); crw=runs(cal,cal_prob,E)
                old_condition=condition in ('A_original','B_short_in_sample','C_gap','D_heldout_P','E_reduced_in_sample')
                tags=dict(patient_id=pid,fold=fold,variant=variant,condition=condition)
                # Verify prior result before fitting the new rule. Reuse exact prior
                # cutoffs instead of the expensive positive-cap exhaustive search.
                if old_condition:
                    vals={}
                    for r in TARGETS:
                        old=previous[(previous.patient_id==pid)&(previous.variant==variant)&(previous.condition==condition)&(previous.target_fa_per_24h==r)]
                        if len(old)!=1: fail(f'Missing previous {tags} {r}')
                        old=old.iloc[0]; cut=float(old.cutoff); cap=math.floor(r*h/24+1e-12)
                        if not np.isclose(h,old.calibration_hours,atol=1e-7,rtol=0) or cap!=old.cap: fail('Calibration duration/cap mismatch')
                        n=sum(len(E.alarms_for_run(w,cut)) for w in crw.values()) if condition!='A_original' else None
                        if condition!='A_original' and n!=old.calibration_alarms: fail('Prior calibration alarm count mismatch')
                        vals[r]=(cut,n,h,cap)
                else:
                    vals=calibration(cal,cal_prob,condition,E,C)
                for r,(cut,n,h,cap) in vals.items():
                    stats=E.score_runs(rw,tagged,cut,test_hours=th,usable_test_hours=uh)
                    if old_condition:
                        old=previous[(previous.patient_id==pid)&(previous.variant==variant)&(previous.condition==condition)&(previous.target_fa_per_24h==r)].iloc[0]
                        for k in ['n_seizures','n_detected','n_false_alarms','n_neutral_straddle_alarms','n_seizures_fully_dropped','test_hours','usable_test_hours','fa_per_24h','sensitivity']:
                            if not np.isclose(stats[k],old[k],atol=1e-7,rtol=0): fail(f'{tags} {r}: prior {k} mismatch')
                    results.append(dict(**tags,method='integer',status='ok',target_fa_per_24h=r,calibration_hours=h,calibration_alarms=n,cap=cap,expected_calibration_alarms=r*h/24,**stats))
                sm,audit,points,reason=fit_tail(crw,h,E)
                diagnostics.append(dict(**tags,calibration_hours=h,fit_status=reason,**audit))
                knots.extend(dict(**tags,**pt) for pt in points)
                for r in TARGETS:
                    v=sm.get(r,dict(status=reason))
                    base=dict(**tags,method='smooth',target_fa_per_24h=r,calibration_hours=h,cap=math.floor(r*h/24+1e-12),expected_calibration_alarms=r*h/24)
                    if v['status']!='ok':
                        results.append(dict(**base,status=v['status'])); continue
                    stats=E.score_runs(rw,tagged,v['cutoff'],test_hours=th,usable_test_hours=uh)
                    results.append(dict(**base,status='ok',calibration_alarms=v['calibration_alarms'],extrapolated=v['extrapolated'],above_observed_max=v['above_observed_max'],**stats))
            for variant,model,col in [('threshold_only',gm,'generic'),('personalized',pm,'personalized')]:
                ts=predict(model,t,pid); diff=float(np.max(np.abs(ts-reference[col].to_numpy())))
                audits.append(dict(patient_id=pid,variant=variant,max_abs_score_difference=diff,n_test_windows=len(t)))
                atomic_csv(pd.DataFrame(audits),out/'reproduction_audit.csv')
                if diff>TOL: fail(f'{pid} {variant}: score reproduction failed (max diff {diff:.6g}); inspect original environment before continuing')
                evaluate(variant,'A_original',model,ts,bg)
                if plan['full_background_h']>=24:
                    early=take_early(bg,4*3600); late=take_late(bg,4*3600)
                    assert abs(hours(early)-4)*3600<=2+EPS and abs(hours(late)-4)*3600<=2+EPS
                    assert (early.abs_s+2).max()<=late.abs_s.min()+EPS
                    evaluate(variant,'G_early_4h',model,ts,early)
                    evaluate(variant,'H_late_4h',model,ts,late)
                if b is not None:
                    evaluate(variant,'B_short_in_sample',model,ts,b)
                    evaluate(variant,'C_gap',model,ts,c)
                if dd is not None:
                    if variant=='personalized':
                        px2,py2,pw2=P.patient_set(train_bg,seiz,1.,d.montage[pid],True)
                        reduced=P.personalized_model(gx,gy,gw,px2,py2,pw2)
                        ts2=predict(reduced,t,pid)
                    else:
                        reduced=model; ts2=ts
                    evaluate(variant,'D_heldout_P',reduced,ts2,dd)
                    evaluate(variant,'E_reduced_in_sample',reduced,ts2,e)
            atomic_csv(pd.DataFrame(results),out/'per_patient.csv')
            atomic_csv(pd.DataFrame(diagnostics),out/'fit_diagnostics.csv')
            atomic_csv(pd.DataFrame(knots),out/'tail_knots.csv')
            print('DONE',pid,flush=True)
        del gx,gy,gw,gm
    from summarize_smooth import summarize_smooth
    summarize_smooth(pd.DataFrame(results),out)
    (out/'COMPLETE.txt').write_text(f'Completed {len(ids)} patient(s); smoke={args.smoke}; exploratory only.\n')
    print('COMPLETE:',out,flush=True)

if __name__=='__main__': main()
