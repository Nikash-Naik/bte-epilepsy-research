"""Independent, read-only exploratory audit of SeizeIT2 v1.2 cohort-size outputs.
Usage: python analyze_cohort_sizes.py --root <seizeit2_personalization> --out <output_folder>
Primary patient is the resampling unit; multiple training-subset draws are averaged within patient.
No confirmatory hypothesis testing, no model retraining.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def ci_boot(x, reps=10000, seed=20261123):
    x=np.asarray(x, dtype=float)
    rng=np.random.default_rng(seed)
    samples=x[rng.integers(0,len(x),size=(reps,len(x)))].mean(axis=1)
    return [float(q) for q in np.quantile(samples,[.025,.975])]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    o=args.out; o.mkdir(parents=True, exist_ok=True)
    root=args.root
    cs=root/'results_v1.2_cohort_scaling'
    fs=sorted(cs.glob('cs_n???_d?.csv'))
    assert len(fs)==15, f'Expected 15 subset draws, got {len(fs)}'
    s=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
    primary=pd.read_csv(root/'results_v1.1/primary_per_patient.csv')
    p=primary[['patient_id','auroc_generic','auroc_personalized','auroc_background_only']].rename(columns={'auroc_generic':'generic','auroc_personalized':'personalized','auroc_background_only':'background_only'})
    p=p.assign(n=100,draw=0)
    assert len(primary)==43 and primary.patient_id.nunique()==43
    assert s.groupby(['n','draw']).size().eq(43).all()
    assert sorted(s.n.unique().tolist())==[10,25,50]
    assert set(s.patient_id)==set(p.patient_id)
    assert len(s)==645
    assert s.groupby('patient_id')[['n_pos','n_neg']].nunique().eq(1).all().all()
    assert s.groupby(['n','draw']).patient_id.nunique().eq(43).all()
    # Validate no test-patient leakage and nesting of training subsets.
    subsets=pd.read_csv(cs/'cs_training_subsets.csv')
    assert len(subsets)==75
    for (draw,fold),grp in subsets.groupby(['draw','fold']):
        d={int(r.n):set(str(r.train_patients).split()) for r in grp.itertuples()}
        assert len(d)==3 and d[10].issubset(d[25]) and d[25].issubset(d[50]),(draw,fold)
        assert all(len(d[n])==n for n in [10,25,50])
    saved=pd.read_csv(cs/'cs_summary.csv')
    allrows=pd.concat([s,p],ignore_index=True,sort=False)
    for name,high,low in [('gain','personalized','generic'),('own_seizure','personalized','background_only'),('background_gain','background_only','generic')]:
        allrows[name]=allrows[high]-allrows[low]
    pt=allrows.groupby(['patient_id','n'],as_index=False)[['generic','personalized','background_only','gain','own_seizure','background_gain']].mean()
    assert pt.groupby('n').size().to_dict()=={10:43,25:43,50:43,100:43}
    means=pt.groupby('n')[['generic','personalized','background_only','gain','own_seizure','background_gain']].mean()
    for r in saved.itertuples():
        assert abs(means.loc[r.n,'generic']-r.generic_auroc)<1e-12
        assert abs(means.loc[r.n,'personalized']-r.personalized_auroc)<1e-12
        assert abs(means.loc[r.n,'gain']-r.gain_vs_generic)<1e-12
        assert abs(means.loc[r.n,'own_seizure']-r.gain_vs_background_only)<1e-12
    wide=pt.pivot(index='patient_id',columns='n')
    def arr(col,n):return wide[(col,n)].to_numpy()
    comp={}
    for col in ['generic','personalized','background_only','gain','own_seizure','background_gain']:
        v=arr(col,100)-arr(col,10)
        comp[col]={'mean_change_100_minus_10':float(v.mean()),'95pct_patient_bootstrap_ci':ci_boot(v),'n_increased':int((v>0).sum()),'n_decreased':int((v<0).sum()),'median_change':float(np.median(v))}
    # The difference in generic-minus-personalized changes is algebraically the negative of gain change.
    # Report separately without implying independent evidence.
    corrs={}
    for n in [10,25,50,100]:
        x=arr('generic',n);y=arr('gain',n)
        r,pv=spearmanr(x,y)
        corrs[str(n)]={'spearman_generic_vs_gain':float(r),'descriptive_p':float(pv),'pearson_generic_vs_gain':float(pearsonr(x,y).statistic)}
    # no automatic p-value for central claim (gain = personalized - baseline is coupled).
    filt={}
    for exclusions in [[],['sub-051'],['sub-022'],['sub-051','sub-022']]:
        z=pt[~pt.patient_id.isin(exclusions)]
        m=z.groupby('n')[['generic','personalized','gain','own_seizure']].mean()
        filt[','.join(exclusions) or 'all']={'n_patients':int(z.patient_id.nunique()),'gain_by_cohort_size':{str(k):float(v) for k,v in m['gain'].items()},'generic_10_to_100':float(m.loc[100,'generic']-m.loc[10,'generic']),'personalized_10_to_100':float(m.loc[100,'personalized']-m.loc[10,'personalized']),'gain_change_10_to_100':float(m.loc[100,'gain']-m.loc[10,'gain'])}
    # Compute within-subset draw stability and trend per patient.
    draw_cohort=allrows.groupby(['n','draw'])[['generic','personalized','gain','own_seizure']].mean().reset_index()
    slopes=[]
    for pid,g in pt.groupby('patient_id'):
        logn=np.log2(g.n.to_numpy())
        slopes.append({'patient_id':pid,**{f'slope_{c}_per_log2_n':float(np.polyfit(logn,g[c],1)[0]) for c in ['generic','personalized','gain','own_seizure']}})
    slopes=pd.DataFrame(slopes)
    stats={
        'provenance':{'source':'User-supplied bte-epilepsy-research-main (7).zip, snapshot 2026-11-18','protocol':'prereg-v1.2-cs','primary':'prereg-v1.1','patient_count':43,'per_size_draw_count':{'10':5,'25':5,'50':5,'100':1},'subset_files':15,'n_rows':len(allrows),'complete_nesting':True,'subject_to_same_fixed_w':1},
        'mean_by_size':{str(n):{k:float(v) for k,v in row.items()} for n,row in means.iterrows()},
        'paired_10_vs_100':comp,'correlations_caution_mathematical_coupling':corrs,'sensitivity_exclusions':filt,
        'patient_trend':{'n_patients_with_negative_gain_slope':int((slopes.slope_gain_per_log2_n<0).sum()),'n_patients_with_positive_generic_slope':int((slopes.slope_generic_per_log2_n>0).sum()),'n_patients_with_positive_personalized_slope':int((slopes.slope_personalized_per_log2_n>0).sum()),'n_patients_with_negative_own_seizure_slope':int((slopes.slope_own_seizure_per_log2_n<0).sum())}
    }
    (o/'cohort_audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    pt.to_csv(o/'cohort_per_patient_averaged.csv',index=False)
    allrows.to_csv(o/'cohort_per_patient_all_draws.csv',index=False)
    slopes.to_csv(o/'patient_slopes.csv',index=False)
    draw_cohort.to_csv(o/'draw_level_summary.csv',index=False)
    # Figures: balanced scientific graphics, no pseudo sample size inflation.
    fig,ax=plt.subplots(figsize=(7.4,4.4))
    for col,label in [('generic','Generic'),('personalized','Personalized'),('background_only','Background-only')]:
        ax.plot(means.index,means[col],marker='o',linewidth=2,label=label)
    ax.set(xlabel='Number of generic training patients',ylabel='Mean test AUROC',title='Baseline rises substantially; personalized AUROC changes modestly')
    ax.set_ylim(.71,.89);ax.set_xticks([10,25,50,100]);ax.grid(alpha=.22)
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(o/'cohort_model_performance.png',dpi=210);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.4))
    n=np.array(means.index)
    ax.plot(n,means['gain'],marker='o',linewidth=2,label='Personalized − generic')
    ax.plot(n,means['own_seizure'],marker='s',linewidth=2,label='Personalized − background-only')
    ax.axhline(0,linestyle='--',alpha=.4)
    for name,c in [('gain','gain_vs_generic'),('own_seizure','gain_vs_background_only')]:
        ax.fill_between(n,saved[f'{c}_lo'],saved[f'{c}_hi'],alpha=.12)
    ax.set(xlabel='Generic training cohort size',ylabel='Mean AUROC difference',title='Two distinct notions of personalization benefit')
    ax.set_xticks([10,25,50,100]);ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout();fig.savefig(o/'cohort_contrasts.png',dpi=210);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.6,5))
    xx=arr('generic',100)-arr('generic',10)
    yy=arr('personalized',100)-arr('personalized',10)
    ax.scatter(xx,yy,alpha=.72,s=40)
    for label in ['sub-051','sub-022']:
        idx=list(wide.index).index(label)
        ax.annotate(label,(xx[idx],yy[idx]),xytext=(5,6),textcoords='offset points',fontsize=9)
    lo=min(xx.min(),yy.min(),-.05);hi=max(xx.max(),yy.max(),.3)
    ax.plot([lo,hi],[lo,hi],linestyle='--',alpha=.55)
    ax.axvline(0,alpha=.3);ax.axhline(0,alpha=.3)
    ax.set(xlabel='Generic AUROC change (100−10 patients)',ylabel='Personalized AUROC change (100−10 patients)',title='Matched patient changes across training cohort size')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(o/'matched_patient_changes.png',dpi=210);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    sample=pt.pivot(index='patient_id',columns='n',values='gain')
    for _,r in sample.iterrows():ax.plot([10,25,50,100],r.values,color='grey',alpha=.20,linewidth=0.8)
    ax.plot(means.index,means.gain,linewidth=3,marker='o',color='black',label='Patient mean')
    ax.axhline(0,linestyle='--',alpha=.4)
    ax.set(xlabel='Generic training patients',ylabel='Personalization AUROC gain',title='Patient-level trajectories, with mean overlay')
    ax.set_xticks([10,25,50,100]);ax.grid(alpha=.15);fig.tight_layout();fig.savefig(o/'patient_gain_trajectories.png',dpi=210);plt.close(fig)
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
