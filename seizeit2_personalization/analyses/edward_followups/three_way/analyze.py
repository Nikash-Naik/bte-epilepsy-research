"""Post hoc three-way budget contrasts using existing patient sweep. No model fitting."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

BUDGETS=[.25,.5,1,2,5,10]
POLICIES={'G_fold':('calibrated_shift','generic'),'G_shared':('common_threshold','generic'),'T':('calibrated_shift','threshold_only'),'P':('calibrated_shift','personalized')}
CONTRASTS=[('T','G_fold'),('P','T'),('P','G_fold'),('T','G_shared'),('P','G_shared')]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(a.input,float_precision='round_trip'); ids=sorted(d.patient_id.unique()); n=len(ids); assert n==43 and len(d)==275372
 assert not d.duplicated(['mode','variant','patient_id','grid']).any()
 assert (d.n_seizures>0).all() and (d.test_hours>0).all()
 np.testing.assert_allclose(d.sensitivity,d.n_detected/d.n_seizures,rtol=0,atol=1e-12);np.testing.assert_allclose(d.fa_per_24h,24*d.n_false_alarms/d.test_hours,rtol=0,atol=1e-12)
 assert d.groupby('patient_id')[['n_seizures','test_hours']].nunique().max().max()==1
 assert d.groupby('patient_id').n_seizures.first().sum()==451
 w=np.random.default_rng(0).multinomial(n,np.full(n,1/n),size=10000)/n
 opts={}; reps={}; out=[]; selections=[]
 for name,(mode,v) in POLICIES.items():
  q=d[(d['mode']==mode)&(d.variant==v)]; grids=sorted(q.grid.unique()); assert len(grids)==(729 if mode=='calibrated_shift' else 406)
  s=q.pivot(index='patient_id',columns='grid',values='sensitivity').reindex(index=ids,columns=grids).to_numpy(); f=q.pivot(index='patient_id',columns='grid',values='fa_per_24h').reindex(index=ids,columns=grids).to_numpy(); assert np.isfinite(s).all() and np.isfinite(f).all()
  ms=s.mean(0);mf=f.mean(0);bs=w@s;bf=w@f
  for b in BUDGETS:
   ix=np.flatnonzero(mf<=b+1e-12);i=min(ix,key=lambda i:(-ms[i],mf[i],-i)); best=np.where(bf<=b+1e-12,bs,-np.inf).max(1); assert np.isfinite(best).all()
   opts[name,b]=(ms[i],mf[i],grids[i]);reps[name,b]=best
   selections.append(dict(policy=name,budget=b,sensitivity=ms[i],achieved_far=mf[i],grid=grids[i]))
 for b in BUDGETS:
  for v,c in CONTRASTS:
   s,f,g=opts[v,b];t,h,j=opts[c,b]; delta=reps[v,b]-reps[c,b];lo,hi=np.quantile(delta,[.025,.975]);tol=min(.25,.1*b)
   out.append(dict(budget=b,variant=v,comparator=c,n=n,grid=g,comparator_grid=j,sensitivity=s,comparator_sensitivity=t,achieved_far=f,comparator_far=h,far_gap=f-h,tolerance=tol,matched_within_tolerance=abs(f-h)<=tol,delta_pp=100*(s-t),ci_low_pp=100*lo,ci_high_pp=100*hi))
  for g in ['G_fold','G_shared']:
   np.testing.assert_allclose(reps['P',b]-reps[g,b],(reps['P',b]-reps['T',b])+(reps['T',b]-reps[g,b]),atol=1e-12)
 result=pd.DataFrame(out); selected=pd.DataFrame(selections); ref=pd.read_csv(a.reference)
 for r in result.itertuples():
  if (r.variant,r.comparator) not in [('P','T'),('T','G_fold')]:continue
  v='personalized' if r.variant=='P' else 'generic'; rr=ref[(ref['mode']=='calibrated_shift')&(ref.variant==v)&(ref.budget==r.budget)].iloc[0];expected=np.array([rr.delta_sensitivity,rr.delta_ci_low,rr.delta_ci_high])*100
  if v=='generic':expected=-expected[[0,2,1]]
  np.testing.assert_allclose([r.delta_pp,r.ci_low_pp,r.ci_high_pp],expected,atol=1e-9,rtol=0)
 for b in BUDGETS:
  rr=ref[(ref['mode']=='common_threshold')&(ref.variant=='generic')&(ref.budget==b)].iloc[0];np.testing.assert_allclose(opts['G_shared',b][:2],[rr.sensitivity,rr.achieved_far],atol=1e-12)
 result.to_csv(a.out/'three_way_contrasts.csv',index=False);selected.to_csv(a.out/'selected_operating_points.csv',index=False)
 (a.out/'validation.json').write_text(json.dumps({'source_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'n_patients':n,'n_seizures':451,'sweep_rows':len(d),'bootstrap_seed':0,'resamples':10000,'verified_original_contrasts':12,'verified_shared_generic_points':6,'paired_additivity_checked':True,'denominator':'recorded test hours','status':'post hoc; no new raw score sweep or model retraining'},indent=2))
 print(result[['budget','variant','comparator','achieved_far','comparator_far','matched_within_tolerance','delta_pp','ci_low_pp','ci_high_pp']].round(3).to_string(index=False))
if __name__=='__main__': main()
