"""Compare generated periods against official patient-level eligibility once seizure annotations arrive.
Run: python code/compare_eligibility.py splits/periods_k.csv data_summary/people_left.csv
"""
import sys
import pandas as pd
if len(sys.argv)!=3: raise SystemExit('Usage: python code/compare_eligibility.py splits/periods_k.csv data_summary/people_left.csv')
p=pd.read_csv(sys.argv[1]); ref=pd.read_csv(sys.argv[2]).set_index('patient')
fail=[]
for k,g in [(1,6),(3,6),(5,6),(3,12),(3,24)]:
    col=f'k{k}_{g}h'; subset=p[(p.k==k)&(p.gap_h==g)].set_index('patient_id')
    if set(subset.index)!=set(ref.index): raise SystemExit(f'patient mismatch for {col}')
    got=subset['eligible'].astype(str).str.lower().eq('true')
    want=ref[col].astype(str).str.lower().eq('true')
    bad=got.index[got!=want].tolist()
    print(f'{col}: generated {got.sum()}, official {want.sum()}, mismatches {len(bad)}')
    if bad: fail.append((col,bad))
if fail:
    for col,bad in fail: print(col,':',', '.join(bad))
    raise SystemExit(1)
print('ALL PATIENT-LEVEL ELIGIBILITY COMPARISONS PASS')
