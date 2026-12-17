import numpy as np
import pandas as pd
from pathlib import Path

PAIRS=[('C_gap','B_short_in_sample'),('D_heldout_P','E_reduced_in_sample'),('C_gap','A_original'),('D_heldout_P','A_original'),('G_early_4h','A_original'),('H_late_4h','A_original'),('H_late_4h','G_early_4h')]
METRICS=['fa_per_24h','sensitivity']

def summarize_smooth(rows,out):
    rows=rows.copy();
    for k in ['extrapolated','above_observed_max']:
        if k not in rows: rows[k]=np.nan
    ok=rows[rows.status=='ok'].copy(); summary=[]; contrasts=[]; coverage=[]
    for (v,c,m,r),g in rows.groupby(['variant','condition','method','target_fa_per_24h']):
        x=g[g.status=='ok']; n=len(x)
        coverage.extend(dict(variant=v,condition=c,method=m,target=r,status=st,n=int(ct)) for st,ct in g.status.value_counts().items())
        summary.append(dict(variant=v,condition=c,method=m,target=r,n=n,n_attempted=len(g),sensitivity=x.sensitivity.mean(),fa_per_24h=x.fa_per_24h.mean(),median_fa=x.fa_per_24h.median(),mean_overshoot=(x.fa_per_24h-r).mean(),proportion_meeting_target=(x.fa_per_24h<=r+1e-6).mean(),mean_calibration_h=x.calibration_hours.mean(),zero_cap_fraction=(x.cap==0).mean(),mean_calibration_alarms=x.calibration_alarms.mean(),extrapolated_fraction=x.extrapolated.dropna().astype(float).mean(),above_max_fraction=x.above_observed_max.dropna().astype(float).mean()))
    def add(v,r,label,method,metric,series,**extra):
        series=series.dropna().sort_index(); n=len(series)
        if not n: return
        a=series.to_numpy(float); ix=np.random.default_rng(0).integers(0,n,size=(10000,n)); lo,hi=np.percentile(a[ix].mean(axis=1),[2.5,97.5])
        contrasts.append(dict(variant=v,target=r,contrast=label,method=method,metric=metric,n=n,mean_difference=a.mean(),ci_low=lo,ci_high=hi,**extra))
    for (v,r),g in ok.groupby(['variant','target_fa_per_24h']):
        for metric in METRICS:
            tab=g.pivot(index='patient_id',columns=['condition','method'],values=metric)
            def col(c,m): return tab[(c,m)] if (c,m) in tab else pd.Series(index=tab.index,dtype=float)
            for c in g.condition.unique():
                a,b=col(c,'smooth'),col(c,'integer'); both=a.notna()&b.notna()
                add(v,r,c,'smooth_minus_integer',metric,a-b,mean_a=a[both].mean(),mean_b=b[both].mean())
            for a,b in PAIRS:
                for m in ['integer','smooth']:
                    aa,bb=col(a,m),col(b,m); both=aa.notna()&bb.notna()
                    add(v,r,f'{a} minus {b}',m,metric,aa-bb,mean_a=aa[both].mean(),mean_b=bb[both].mean())
                # Same patients across all four arms for direct comparisons.
                si=col(a,'smooth')-col(b,'smooth'); ii=col(a,'integer')-col(b,'integer'); both=si.notna()&ii.notna()
                add(v,r,f'{a} minus {b}','difference_in_differences',metric,si-ii,mean_a=si[both].mean(),mean_b=ii[both].mean())
    for name,records in [('summary',summary),('paired_contrasts',contrasts),('fit_coverage',coverage)]:
        pd.DataFrame(records).to_csv(Path(out)/f'{name}.csv',index=False)
