"""Audit the official eligibility table without accessing EEG or seizure timestamps.
Run from project root: python code/audit_ready.py
"""
import csv
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((BASE/'data_summary/people_left.csv').open(newline='')))
assert len(rows)==125 and len({r['patient'] for r in rows})==125
assert sum(int(r['n_seizures']) for r in rows)==883
expected={'k1_6h':72,'k3_6h':43,'k5_6h':28,'k3_12h':37,'k3_24h':27}
for key,n in expected.items():
    got=sum(r[key].strip().lower()=='true' for r in rows)
    assert got==n,(key,got,n)
    print(f'{key}: {got} PASS')
primary={r['patient'] for r in rows if r['k3_6h'].lower()=='true'}
pilot=set('sub-005 sub-008 sub-012 sub-014 sub-021 sub-024 sub-025 sub-028 sub-029 sub-040 sub-043 sub-044 sub-045 sub-062 sub-064 sub-065 sub-068 sub-075 sub-076 sub-085 sub-094 sub-100 sub-104 sub-107 sub-114 sub-118 sub-122 sub-123 sub-125'.split())
assert len(pilot)==29
assert not primary.intersection(pilot), sorted(primary.intersection(pilot))
print('pilot/primary overlap: 0 PASS')
print('125 patients, 883 seizures, official eligibility summary verified')
