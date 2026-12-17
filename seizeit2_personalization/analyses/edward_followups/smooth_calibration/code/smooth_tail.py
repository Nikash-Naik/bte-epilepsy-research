"""Exploratory smooth event-rate tail: fits ONLY permitted calibration scores."""
import numpy as np
from scipy.special import expit, logit

QUANTILES = (.50,.60,.70,.80,.85,.90,.95,.975)
BLOCK_S = 300.
TARGETS = (1,2,5)

def fit_tail(rw, h, E):
    # 5-min run-clock bin maxima are used ONLY to choose high-score knots;
    # event counts, not window or block exceedances, define the fitted rate.
    smooth = [E.smooth_run(w) for w in rw.values()]
    peaks=[]
    for st,sm in smooth:
        if len(st):
            bins=np.floor(st/BLOCK_S).astype(np.int64)
            starts=np.r_[0,np.flatnonzero(np.diff(bins))+1]
            peaks.extend(np.maximum.reduceat(sm,starts))
    def count(c):
        return sum(len(E.alarms_from_smoothed(st,sm,float(c))) for st,sm in smooth)
    audit=dict(n_bins=len(peaks),n_knots=0,n_distinct_counts=0,slope=None,intercept=None,r2=None,
               max_calibration_score=max(float(sm.max()) for st,sm in smooth if len(sm)))
    knots=[]
    if len(peaks)<12:
        return {},audit,knots,'fewer_than_12_occupied_bins'
    for c in np.unique(np.quantile(peaks,QUANTILES)):
        if not 0<c<1: continue
        n=count(c)
        knots.append(dict(cutoff=float(c),alarm_count=n,fa_per_24h=24*n/h,used=n>0))
    pos=[k for k in knots if k['used']]
    audit.update(n_knots=len(pos),n_distinct_counts=len({k['alarm_count'] for k in pos}))
    if len(pos)<4 or audit['n_distinct_counts']<3:
        return {},audit,knots,'insufficient_positive_tail_knots'
    x=logit([k['cutoff'] for k in pos]); y=np.log([k['fa_per_24h'] for k in pos])
    slope,intercept=np.polyfit(x,y,1)
    pred=intercept+slope*x
    r2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
    audit.update(slope=float(slope),intercept=float(intercept),r2=float(r2),
                 min_fit_rate=float(np.exp(y.min())),max_fit_rate=float(np.exp(y.max())))
    if not np.isfinite([slope,intercept,r2]).all() or slope>=0:
        return {},audit,knots,'nondecreasing_or_invalid_tail'
    result={}
    for r in TARGETS:
        z=(np.log(r)-intercept)/slope
        c=float(expit(z))
        if not 0<c<1 or not np.isfinite(c):
            result[r]=dict(status='cutoff_outside_open_unit_interval'); continue
        # Do not extrapolate down toward the bulk of the distribution.
        if z < x.min()-1e-12:
            result[r]=dict(status='target_above_fitted_tail'); continue
        result[r]=dict(status='ok',cutoff=c,calibration_alarms=count(c),
                       expected_calibration_alarms=r*h/24.,extrapolated=bool(z>x.max()),
                       above_observed_max=bool(c>audit['max_calibration_score']))
    return result,audit,knots,'ok'
