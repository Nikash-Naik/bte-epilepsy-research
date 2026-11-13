#!/usr/bin/env python3
"""Export frozen-generic predictions on P_k BACKGROUND ONLY; NEVER T_k.

Use the existing SeizeIT2 LightGBM data loading, fold construction, masking,
feature engineering and training routines verbatim. This script is a
calibration-input exporter, *not* a threshold tuner and *not* a test scorer.

Requires original parquet features, 10:1 sampled training background, exact
recordings/seizures, splits, and SAME software/environment as official Week 3.
Before using scores, audit their hashes & compare fold/test provenance with
Week3 scorer. Does not create or assume recorded-hour denominators.

Example (one frozen k=3,6h configuration):
python scripts/export_pk_generic_scores.py \\
  --features /private/path/SeizeIT2/features \\
  --background /private/path/SeizeIT2/background_subsample \\
  --splits seizeit2_personalization/splits_exact \\
  --recordings /private/path/recordings_exact.csv \\
  --seizures /private/path/seizures.csv \\
  --reference-meta /private/path/scores_primary_k3_g6_meta.json \\
  --output-dir /private/path/pk_generic_k3_g6 \\
  --ack-calibration-only

Never upload identifiable derived EEG probabilities or scores to the repo.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    with path.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
        return h.hexdigest()


def _module(path: Path):
    spec=importlib.util.spec_from_file_location('seizeit2_official_personalize', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Unable to import frozen LightGBM code: {path}')
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def export(args):
    if not args.ack_calibration_only:
        raise SystemExit('Explicit --ack-calibration-only required (no protected test scoring)')
    code=args.official_code.resolve()
    meta_path=args.reference_meta.resolve()
    meta=json.loads(meta_path.read_text())
    if meta.get('prereg_tag') != 'prereg-v1.1':
        raise ValueError('Frozen prereg-v1.1 metadata required')
    for key in ('k','gap_h','n_patients','patients','strict','montage','lgb_params'):
        if key not in meta:
            raise ValueError(f'Reference metadata lacks required field {key!r}')
    if meta['strict'] is not False or meta['montage'] is not True:
        raise ValueError('This exporter was reviewed for frozen strict=false and montage=true only')
    official=_module(code)
    if meta['lgb_params'] != official.LGB_PARAMS:
        raise ValueError('LightGBM configuration differs from official score run')
    d=official.Data(list(args.features),args.background,args.splits,args.recordings,args.seizures)
    pids=sorted(meta['patients'])
    if len(pids) != meta['n_patients'] or len(set(pids)) != len(pids):
        raise ValueError('Malformed official metadata patient list')
    gen=official.Generic(d, strict=meta['strict'], use_montage=meta['montage'])
    directory=args.output_dir.resolve()
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError('Refusing to overwrite any existing calibration outputs; use a fresh directory')
    directory.mkdir(parents=True,exist_ok=True)
    # Preserves fold-specific generic fit semantics used by run_score.
    models={}
    manifest=[]
    for ix,pid in enumerate(pids,1):
        fold=int(d.fold_of[pid])
        if fold not in models:
            train=[q for q,f in d.fold_of.items() if f != fold]
            assert pid not in train and all(d.fold_of[q]!=fold for q in train)
            gx,gy,gw=gen.training(train)
            models[fold]=official.fit(gx,gy,gw)
        gm=models[fold]
        period=d.period(pid, int(meta['k']), int(meta['gap_h']))
        raw=d.features(pid)
        bg,_=official.patient_data(d,pid,int(meta['k']),period,raw)
        if bg.empty:
            raise ValueError(f'{pid}: empty P_k eligible background')
        if not (bg.label == 0).all():
            raise ValueError(f'{pid}: nonbackground windows included')
        if not (bg.abs_s + official.WIN < float(period.test_start_h)*3600 + 1e-6).all():
            raise ValueError(f'{pid}: P_k calibration crosses protected T_k boundary')
        if bg.duplicated(['run','start_s']).any():
            raise ValueError(f'{pid}: duplicate background windows')
        bg=bg.sort_values(['run','start_s'])
        probs=gm.predict_proba(official.matrix(bg,d.montage[pid], True))[:,1]
        if not np.isfinite(probs).all() or np.any(probs<0) or np.any(probs>1):
            raise ValueError(f'{pid}: invalid generic model probabilities')
        # Training and personalization are deliberately NOT written out:
        # calibration export contains only per-window P_k background scores.
        output=directory/f'{pid}_pk_generic.parquet'
        out=bg[['run','start_s','label']].copy()
        out.insert(0,'patient_id',pid)
        out['generic']=probs
        out.to_parquet(output,index=False)
        manifest.append(dict(patient_id=pid,fold=fold,k=meta['k'],gap_h=meta['gap_h'],
                             windows=len(out),file=output.name,sha256=sha256(output),
                             latest_score_end_s=float((bg.abs_s+official.WIN).max()),
                             test_start_s=float(period.test_start_h)*3600.0))
        print(f'[{ix}/{len(pids)}] {pid}: {len(out):,} P_k background rows (NO T_k scored)',flush=True)
    record={'kind':'P_k generic background calibration-only export',
        'allowed_uses':['calibration-only; no test-period cutoff tuning'],
        'prereg_tag':'prereg-v1.1',
        'prereg_commit':meta.get('prereg_tag_commit'),
        'reference_meta_sha256':sha256(meta_path),
        'official_code_sha256':sha256(code),
        'recordings_sha256':sha256(args.recordings),
        'seizures_sha256':sha256(args.seizures),
        'folds_sha256':sha256(args.splits/'folds.csv'),
        'periods_sha256':sha256(args.splits/'periods_k.csv'),
        'n_patients':len(manifest),'patients':manifest,
        'warning':'No recorded-hours denominator computed or inferred; validate masks and QC before thresholds.'}
    (directory/'pk_generic_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    repo=Path(__file__).resolve().parents[1]
    ap.add_argument('--official-code',type=Path,default=repo/'seizeit2_personalization/code/personalize.py')
    ap.add_argument('--features',type=Path,nargs='+',required=True)
    ap.add_argument('--background',type=Path,required=True)
    ap.add_argument('--splits',type=Path,required=True)
    ap.add_argument('--recordings',type=Path,required=True)
    ap.add_argument('--seizures',type=Path,required=True)
    ap.add_argument('--reference-meta',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--ack-calibration-only',action='store_true')
    args=ap.parse_args()
    export(args)

if __name__=='__main__':
    main()
