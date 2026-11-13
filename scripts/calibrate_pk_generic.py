#!/usr/bin/env python3
"""Calibrate threshold-only cutoffs on earlier P_k background (never T_k).

Required inputs are explicit: (1) exported P_k generic predictions from the
frozen LightGBM code; (2) an INDEPENDENTLY VERIFIED CSV of eligible recorded
background hours. This does not infer denominator from overlapping 2 s windows.
This NEVER uses test labels or test scores and NEVER computes event metrics.

Required hours CSV columns:
  patient_id,calibration_hours,hours_source,audited_mask_sha256

Example:
 python scripts/calibrate_pk_generic.py --pk-dir /private/.../pk_generic_k3_g6 \\
    --hours-csv /private/.../audited_pk_background_hours.csv \\
    --output-dir /private/.../thresholds_k3_g6 --ack-approved-hours
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from pathlib import Path as _Path
sys.path.insert(0,str(_Path(__file__).resolve().parents[1]/'src'))
from event_scorer import RunWindows
from threshold_calibration import calibrate_thresholds


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def validate_hours(data,expected):
    required={'patient_id','calibration_hours','hours_source','audited_mask_sha256'}
    if not required <= set(data):
        raise ValueError('Verified hours CSV missing columns: '+str(sorted(required-set(data))))
    if data.patient_id.duplicated().any() or set(data.patient_id)!=set(expected):
        raise ValueError('Hours CSV patient IDs do not exactly match the P_k export')
    if not np.isfinite(pd.to_numeric(data.calibration_hours,errors='coerce')).all():
        raise ValueError('Non-numeric hours')
    if (pd.to_numeric(data.calibration_hours)<=0).any():
        raise ValueError('Nonpositive hours')
    if data.hours_source.isna().any() or (data.hours_source.astype(str).str.strip()=='').any():
        raise ValueError('Missing recorded-hour provenance')
    hashes=data.audited_mask_sha256.astype(str)
    if not hashes.str.fullmatch('[0-9a-f]{64}').all():
        raise ValueError('Missing exact mask provenance SHA256')
    return data.set_index('patient_id')


def run(args):
    if not args.ack_approved_hours:
        raise SystemExit('--ack-approved-hours required; do not guess recorded-hour denominators')
    directory=Path(args.pk_dir)
    manifest_path=directory/'pk_generic_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    if manifest['kind']!='P_k generic background calibration-only export' or manifest['prereg_tag']!='prereg-v1.1':
        raise ValueError('Unexpected or nonfrozen provenance')
    patients=manifest['patients']
    hours=validate_hours(pd.read_csv(args.hours_csv),[p['patient_id'] for p in patients])
    outputs=[]
    for item in patients:
        pid=item['patient_id']
        source=directory/item['file']
        if sha256(source)!=item['sha256']:
            raise ValueError(f'P_k prediction hash mismatch for {pid}')
        df=pd.read_parquet(source)
        if len(df)!=item['windows'] or not (df.patient_id==pid).all() or not (df.label==0).all():
            raise ValueError(f'Non-background, wrong-patient or missing rows: {pid}')
        if not np.isfinite(df.generic.to_numpy()).all():
            raise ValueError(f'{pid}: nonfinite scores')
        if ((df.generic<0)|(df.generic>1)).any():
            raise ValueError(f'{pid}: outside probability range')
        if df.duplicated(['run','start_s']).any():
            raise ValueError(f'{pid}: duplicate scored windows')
        # Explicit second boundary audit from manifest, no run T_k may be present.
        if float(item['latest_score_end_s']) >= float(item['test_start_s'])-1e-6:
            raise ValueError(f'{pid}: scores touch T_k boundary')
        runs={str(run):RunWindows(chunk.start_s.to_numpy(),chunk.generic.to_numpy())
              for run,chunk in df.groupby('run',sort=True)}
        h=float(hours.loc[pid,'calibration_hours'])
        cutoffs=calibrate_thresholds(runs,calibration_hours=h,
            cutoff_source=f'P_k_generic:{pid}',engine=args.engine,
            allow_over_one=args.allow_over_one)
        for c in cutoffs:
            outputs.append(dict(patient_id=pid,k=item['k'],gap_h=item['gap_h'],
               target_fa_per_24h=c.target_fa_per_24h,cutoff=c.cutoff,
               calibration_alarms=c.calibration_alarm_count,
               calibration_fa_per_24h=c.calibration_fa_per_24h,
               calibration_hours=c.calibration_hours,
               cutoff_source=c.cutoff_source,hours_source=str(hours.loc[pid,'hours_source']),
               audited_mask_sha256=str(hours.loc[pid,'audited_mask_sha256']),
               input_sha256=item['sha256'],candidate_rank=c.candidate_rank))
        print(f'{pid}: P_k thresholds calibrated; T_k not touched',flush=True)
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    csv=out/'threshold_only_cutoffs.csv'
    if csv.exists(): raise FileExistsError(csv)
    pd.DataFrame(outputs).to_csv(csv,index=False)
    manifest_out={'kind':'A7 threshold-only P_k calibration, NOT protected evaluation',
         'protocol':'prereg-v1.1','pk_manifest_sha256':sha256(manifest_path),
         'hours_csv_sha256':sha256(args.hours_csv),
         'cutoffs_sha256':sha256(csv),
         'allow_over_one':args.allow_over_one,
         'number_of_patients':len(patients),'targets':[1,2,5],
         'note':'T_k not accessed. Team must approve denominators and sentinel convention.'}
    (out/'threshold_only_manifest.json').write_text(json.dumps(manifest_out,indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pk-dir',type=Path,required=True)
    ap.add_argument('--hours-csv',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--engine',choices=['numba','python','auto'],default='auto')
    ap.add_argument('--allow-over-one',action='store_true',help='Team-reviewed zero-alarm sentinel only')
    ap.add_argument('--ack-approved-hours',action='store_true')
    run(ap.parse_args())

if __name__=='__main__':
    main()
