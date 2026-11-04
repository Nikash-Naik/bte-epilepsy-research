"""Extract seizure annotations from SeizeIT2 BIDS *_events.tsv into seizures.csv.
Usage: python extract_seizures.py --bids-root PATH --out seizures.csv
Requires eventType, onset, duration and BIDS sub-XXX/run-YY filename tokens.
Review the output and reconcile the count with the expected 883 before use.
"""
import argparse
import re
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bids-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    files = sorted(args.bids_root.rglob('*_events.tsv'))
    if not files:
        raise SystemExit('No *_events.tsv files found. Check --bids-root.')
    rows = []
    for f in files:
        path_text = str(f)
        patient = re.search(r'sub-[A-Za-z0-9]+', path_text)
        run = re.search(r'run-(\d+)', f.name)
        if not patient or not run:
            raise ValueError(f'Cannot identify patient/run from {f}')
        d = pd.read_csv(f, sep='\t')
        missing = {'eventType', 'onset', 'duration'} - set(d.columns)
        if missing:
            raise ValueError(f'{f}: missing {sorted(missing)}; columns={list(d.columns)}')
        sz = d[d['eventType'].astype('string').str.startswith('sz', na=False)].copy()
        for _, row in sz.iterrows():
            rows.append(dict(patient_id=patient.group(), run=int(run.group(1)),
                             onset_s=float(row['onset']), duration_s=float(row['duration'])))
    result = pd.DataFrame(rows, columns=['patient_id', 'run', 'onset_s', 'duration_s'])
    if result.empty:
        raise ValueError('No seizure events found. Verify eventType values.')
    if result[['onset_s', 'duration_s']].isna().any().any() or (result[['onset_s', 'duration_s']] < 0).any().any():
        raise ValueError('Invalid seizure onset/duration values')
    result.sort_values(['patient_id', 'run', 'onset_s']).to_csv(args.out, index=False)
    print(f'Scanned {len(files)} event files; exported {len(result)} seizure events from '
          f'{result.patient_id.nunique()} patients to {args.out}')
    if len(result) != 883:
        print('WARNING: count differs from 883. Investigate before generating final splits.')

if __name__ == '__main__':
    main()
