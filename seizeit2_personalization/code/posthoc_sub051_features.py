"""POST HOC descriptive check of sub-051 (Kiran review, 2026-11-25): personalization-period vs test-period features.
Reads features only (no model scores). Paths: Sindhya's Downloads copies of features/ and background_subsample/."""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, personalize as P
from pathlib import Path as Q
D=Q(r"C:\Users\sindh\Downloads")
d=P.Data([D/"features-20261104T194430Z-1-001"/"features",D/"features-20261104T194430Z-1-002"/"features"],
         D/"background_subsample-20261104T201018Z-1-001"/"background_subsample",Q("splits_exact"),
         Q("data_summary/recordings_exact.csv"),Q("data_summary/seizures.csv"))
pid="sub-051"; f=d.features(pid); per=d.period(pid,3,6)
bg,seiz=P.patient_data(d,pid,3,per,f); t=P.test_windows(d,pid,per,f)
tb,ts=t[t.label==0],t[t.label==1]
print("runs: P_3 background", sorted(bg.run.unique()), len(bg), "| test", sorted(t.run.unique()), "bg",len(tb),"seizure",len(ts))
print("training seizures (windows):",[len(s) for s in seiz], "test seizure windows:", len(ts))
print(d.sz[d.sz.patient_id==pid][["run","seizure_no","onset_s","duration_s"]+[c for c in d.sz.columns if "type" in c]].to_string(index=False))
rows=[]
S=pd.concat(seiz)
for c in P.FEATS:
    rows.append(dict(feature=c, Pk_bg=bg[c].median(), test_bg=tb[c].median(), ratio_bg=tb[c].median()/bg[c].median() if bg[c].median() else np.nan,
                     train_sz=S[c].median(), test_sz=ts[c].median()))
r=pd.DataFrame(rows); print(r.round(3).to_string(index=False))
