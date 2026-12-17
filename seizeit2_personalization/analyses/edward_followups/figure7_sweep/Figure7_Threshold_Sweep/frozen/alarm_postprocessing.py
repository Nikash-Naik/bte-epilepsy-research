"""Week 2 causal smoothing and refractory functions for the D9 reference PR.

These two functions are copied verbatim from the earlier exploratory
``reference/run_pilot.py`` (November 2 alarm-export package). Their original
NumPy return types and timestamp-based averaging are intentionally preserved.

Apply independently within each recording/run. QC-dropped windows must be
excluded before passing scores; the resulting time gap (> 1.5 s) resets the
smoother. This is NOT the complete v4/v5 event scorer.
"""

import numpy as np


def causal_smooth(s,p,seconds):
    if not seconds or not len(p):return p.copy()
    # Reset at QC gaps or run starts; inputs are exactly one recording.
    reset=np.maximum.accumulate(np.where(np.r_[True,np.diff(s)>1.5],np.arange(len(s)),0))
    left=np.searchsorted(s,s-(seconds-1)-1e-8,side='left')
    left=np.maximum(left,reset)
    cum=np.r_[0.,np.cumsum(p,dtype=np.float64)]
    return (cum[1:]-cum[left])/(np.arange(len(s))-left+1)


def refractory_filter(alerts,seconds):
    if not seconds or not len(alerts):return alerts
    accepted=[];last=-np.inf
    for a,b in alerts:
        if a>=last+seconds-1e-9:
            accepted.append((a,b));last=b
    return np.asarray(accepted,dtype=float).reshape(-1,2)
