#!/usr/bin/env python3
"""A7 generic 5-fold CERTIFIED feasibility audit (REVIEW ONLY; no thresholds).

Reads ONLY the previously verified generic-training-fold score archive. Drops
all label != 0 rows; uses the original A6/D9 causal smoother on remaining QC
background rows, independently per (patient, recording-run, outer-fold model).

For each target (1, 2, 5 FA/24h), finds a mathematical *necessary* cutoff
floor using QC islands separated by >301 s. Every active island contributes
at least one alarm after the 300 s refractory, so if there are more than cap
active islands, the cutoff is infeasible. This excludes an infeasible prefix
without assuming alarm count monotonicity. This DOES NOT compute final cutoffs.

Never opens protected T_k, never fits a model or evaluates seizures.
Requires the prior verified archive-audit manifest and matching frozen sources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from math import floor
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from event_scorer import RunWindows, smooth_run

FROZEN_COMMIT = 'd8be8573b4a319b6fc9ade3e64205074105de779'
TARGETS = (1, 2, 5)
HIST_BINS = 4096
GAP_SECONDS = 301.0  # strictly >301 seconds is refractory independent
ROUNDING_TOLERANCE = 1e-9  # reporting tolerance only; NEVER clip scoring values
SCORE_PREFIX = 'generic_trainfold_scores/'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def certified_floor(maxima: np.ndarray, cap: int) -> float:
    """Cutoffs strictly below this are PROVEN infeasible, not approximated.

    If more than `cap` independent QC islands are active, >=cap+1 alarms
    occur. At cutoff <= (cap+1)st-largest island maximum, those islands
    remain active. The next representable float is therefore a safe floor.
    """
    values = np.asarray(maxima, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('island maxima must be finite 1D')
    if (values < -ROUNDING_TOLERANCE).any() or (values > 1 + ROUNDING_TOLERANCE).any():
        raise ValueError('island maxima materially outside [0,1]')
    if cap < 0:
        raise ValueError('cap cannot be negative')
    if len(values) <= cap:
        return 0.0
    # descending index=cap = (cap+1)st largest
    pivot = len(values) - cap - 1
    return float(np.nextafter(float(np.partition(values, pivot)[pivot]), np.inf))


def qc_island_maxima(starts: np.ndarray, smooth: np.ndarray) -> np.ndarray:
    starts = np.asarray(starts, dtype=np.float64)
    smooth = np.asarray(smooth, dtype=np.float64)
    if starts.ndim != 1 or smooth.ndim != 1 or len(starts) != len(smooth):
        raise ValueError('start/score shape mismatch')
    if not len(starts):
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(starts).all() or not np.isfinite(smooth).all():
        raise ValueError('nonfinite background starts/scores')
    if np.any(np.diff(starts) <= 0):
        raise ValueError('timestamps not strictly increasing within run')
    splits = np.flatnonzero(np.diff(starts) > GAP_SECONDS + 1e-8) + 1
    beginnings = np.r_[0, splits]
    endings = np.r_[splits, len(starts)]
    return np.asarray([float(np.max(smooth[a:b])) for a,b in zip(beginnings,endings)], dtype=np.float64)


def histogram_counts(smooth: np.ndarray) -> np.ndarray:
    if not len(smooth):
        return np.zeros(HIST_BINS, dtype=np.int64)
    if (np.any(smooth < -ROUNDING_TOLERANCE) or np.any(smooth > 1 + ROUNDING_TOLERANCE)
        or not np.isfinite(smooth).all()):
        raise ValueError('smoothed scores materially outside [0,1]')
    # Bucketing ONLY; actual scores/island maxima are NOT clipped or changed.
    # If tiny rounding excursions exist, report them for team review.
    index = np.clip((np.clip(smooth,0,1) * HIST_BINS).astype(np.int64),0,HIST_BINS-1)
    return np.bincount(index, minlength=HIST_BINS).astype(np.int64)


def tail_count_bounds(hist: np.ndarray, lower_cutoff: float) -> tuple[int,int]:
    """Lower/upper bounds for number of scored rows >= lower_cutoff.

    Do NOT interpret these as exact unique candidate counts. Bucket labels
    are conservative; actual distinct cutoff candidates <= upper bound.
    """
    if lower_cutoff <= 0:
        return int(hist.sum()), int(hist.sum())
    if lower_cutoff > 1:
        return 0, 0
    edges = np.linspace(0., 1., HIST_BINS+1)
    lo = int(hist[edges[:-1] >= lower_cutoff].sum())
    hi = int(hist[edges[1:] >= lower_cutoff].sum())
    return lo,hi


def load_provenance(archive, folds, fold_hours_audit, hours_csv, audit_manifest):
    m = json.loads(audit_manifest.read_text())
    if (m.get('kind') != 'A7 generic training-fold archive and eligible window-union input verification'
        or m.get('prereg') != 'prereg-v1.1' or m.get('verified_patients') != 125
        or int(m.get('verified_all_rows', -1)) != 41_488_875
        or m.get('cutoffs_computed') is not False
        or m.get('protected_Tk_scored') is not False):
        raise ValueError('Prior full-archive verification manifest is not the expected frozen audit')
    checks = m['source_sha256']
    for p in (archive,folds,fold_hours_audit):
        if checks.get(p.name) != sha256_file(p):
            raise ValueError(f'Frozen audit source SHA256 mismatch: {p.name}')
    return m


def load_reference(folds_path, fold_audit_path, hours_path):
    folds=pd.read_csv(folds_path)
    if not {'patient_id','fold'} <= set(folds):
        raise ValueError('folds.csv missing required columns')
    if len(folds)!=125 or folds.patient_id.duplicated().any():
        raise ValueError('Expected exactly 125 unique training patients')
    assigned=dict(zip(folds.patient_id.astype(str),folds.fold.astype(int)))
    if set(assigned.values())!=set(range(5)) or any(list(assigned.values()).count(i)!=25 for i in range(5)):
        raise ValueError('Not five frozen 25-patient folds')
    ref=pd.read_csv(fold_audit_path).set_index('outer_fold')
    hours=pd.read_csv(hours_path).set_index('outer_fold')
    must_ref={'background_rows','qc_valid_background_union_seconds','training_patients'}
    must_hours={'background_rows','eligible_seconds','eligible_hours','training_patients'}
    if not must_ref<=set(ref) or not must_hours<=set(hours):
        raise ValueError('Missing fold-hours audit columns')
    if len(ref)!=5 or len(hours)!=5 or set(ref.index)!=set(range(5)) or set(hours.index)!=set(range(5)):
        raise ValueError('Fold-hours audit not exactly five folds')
    out={}
    for k in range(5):
        a,b=ref.loc[k],hours.loc[k]
        if (int(a.training_patients)!=100 or int(b.training_patients)!=100
            or int(a.background_rows)!=int(b.background_rows)
            or not np.isclose(float(a.qc_valid_background_union_seconds),float(b.eligible_seconds),rtol=0,atol=1e-3)
            or not np.isclose(float(b.eligible_seconds)/3600,float(b.eligible_hours),rtol=0,atol=1e-8)):
            raise ValueError(f'Fold {k} reconstructed coverage differs from frozen QC hours')
        out[k]={'background_rows':int(a.background_rows),'seconds':float(a.qc_valid_background_union_seconds),
                'hours':float(a.qc_valid_background_union_seconds)/3600.0}
    return assigned,out


def inspect_archive(archive:Path, assigned:dict, reference:dict, *, verbose=True, expected_n_rows=41_488_875):
    import pyarrow.parquet as pq
    islands={k:[] for k in range(5)}
    hists={k:np.zeros(HIST_BINS,dtype=np.int64) for k in range(5)}
    bgrows={k:0 for k in range(5)}
    excursions={k:0 for k in range(5)}
    total_rows=0
    with ZipFile(archive) as z:
        # The already-audited archive SHA256 was verified before opening;
        # no second full-archive decompression pass is necessary here.
        expected={SCORE_PREFIX+pid+'.parquet' for pid in assigned}
        parquet={f for f in z.namelist() if f.endswith('.parquet')}
        if expected != parquet:
            raise ValueError('Wrong archived patient-file names')
        meta=json.loads(z.read(SCORE_PREFIX+'meta.json'))
        if (meta.get('prereg_tag')!='prereg-v1.1' or meta.get('prereg_tag_commit')!=FROZEN_COMMIT
            or meta.get('n_patients')!=125 or meta.get('strict') is not False
            or meta.get('montage') is not True):
            raise ValueError('Generic training-fold archive metadata changed')
        for i,pid in enumerate(sorted(assigned),1):
            heldout=assigned[pid]
            available=tuple(k for k in range(5) if k!=heldout)
            expected_cols={'run','start_s','label'}|{f'generic_fold{k}' for k in available}
            buf=BytesIO(z.read(SCORE_PREFIX+pid+'.parquet'))
            table=pq.ParquetFile(buf)
            if set(table.schema_arrow.names)!=expected_cols:
                raise ValueError(f'{pid}: unexpected score columns')
            df=table.read().to_pandas()
            total_rows+=len(df)
            if df.label.isna().any() or not df.label.isin([0,1]).all() or df.run.isna().any():
                raise ValueError(f'{pid}: invalid labels/run')
            bg=df.loc[df.label.eq(0)]
            for k in available:
                bgrows[k]+=len(bg)
            # Run boundaries and dropout gaps match the same A6/D9 smoother.
            for run,chunk in bg.groupby('run',sort=True):
                starts=chunk.start_s.to_numpy(dtype=np.float64)
                if not len(starts):
                    continue
                if not np.isfinite(starts).all() or (np.diff(starts)<=0).any():
                    raise ValueError(f'{pid} run {run}: timestamps invalid')
                for k in available:
                    scores=chunk[f'generic_fold{k}'].to_numpy(dtype=np.float64)
                    if not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():
                        raise ValueError(f'{pid}/{k}: score outside valid [0,1]')
                    st,sm=smooth_run(RunWindows(starts,scores))
                    excursions[k] += int(((sm < 0) | (sm > 1)).sum())
                    islands[k].extend(qc_island_maxima(st,sm).tolist())
                    hists[k] += histogram_counts(sm)
            if verbose and (i % 25==0 or i==125):
                print(f'Inspected {i}/125 frozen generic-score patient files',flush=True)
        if int(meta.get('n_rows',-1))!=total_rows or total_rows!=expected_n_rows:
            raise ValueError('Unexpected total archived scored windows')
    for k in range(5):
        if bgrows[k]!=reference[k]['background_rows'] or int(hists[k].sum())!=bgrows[k]:
            raise ValueError(f'Fold {k}: background rows differ from frozen QC audit')
    return islands,hists,bgrows,total_rows,excursions


def results_from_islands(islands,hists,reference,excursions=None):
    rows=[]
    for k in range(5):
        maxima=np.asarray(islands[k], dtype=np.float64)
        hours=reference[k]['hours']
        assert len(maxima)>0
        for target in TARGETS:
            cap=floor(target*hours/24 + 1e-12)
            bound=certified_floor(maxima,cap)
            lower,upper=tail_count_bounds(hists[k],bound)
            rows.append({'outer_fold':k,'target_fa_per_24h':target,'eligible_hours':hours,
                'eligible_background_rows':reference[k]['background_rows'],
                'qc_independent_islands':len(maxima),'max_allowed_alarms':cap,
                'certified_first_possible_cutoff':bound,
                'search_tail_rows_lower_bound':lower,
                'search_tail_rows_upper_bound':upper,
                'candidate_count_upper_bound':upper+1,
                'smoothed_floating_roundoff_excursions':int((excursions or {}).get(k,0)),
                'probability_cutoff_infeasible':bool(bound>1.0),
                'status':'PROVEN_INFEASIBLE_0_TO_1' if bound>1 else 'BOUND_ONLY_NOT_CALIBRATED'})
    return pd.DataFrame(rows).sort_values(['outer_fold','target_fa_per_24h'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('archive','folds','fold-hours-audit','hours-csv','audit-manifest','out-dir'):
        p.add_argument('--'+s,required=True,type=Path)
    args=p.parse_args(argv)
    if not args.archive.is_file() or not args.folds.is_file() or not args.hours_csv.is_file():
        p.error('One or more source files are missing')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError('Refusing to overwrite existing audit outputs')
    load_provenance(args.archive,args.folds,args.fold_hours_audit,args.hours_csv,args.audit_manifest)
    assigned,reference=load_reference(args.folds,args.fold_hours_audit,args.hours_csv)
    islands,hists,bgrows,nrows,excursions=inspect_archive(args.archive,assigned,reference)
    results=results_from_islands(islands,hists,reference,excursions)
    if len(results)!=15:
        raise AssertionError('Expected exactly 15 target/fold combinations')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    out=args.out_dir/'generic_fold_certified_feasibility_REVIEW_ONLY.csv'
    results.to_csv(out,index=False,float_format='%.17g')
    hashes={p.name:sha256_file(p) for p in
        (args.archive,args.folds,args.fold_hours_audit,args.hours_csv,args.audit_manifest)}
    manifest={'kind':'A7 generic-fold certified cutoff-floor feasibility, REVIEW ONLY',
      'frozen_prereg':'prereg-v1.1','n_train_patient_files':125,'n_archive_rows':nrows,
      'n_background_scored_rows_across_folds':sum(bgrows.values()),
      'calibration_cutoffs_computed':False,'test_Tk_accessed':False,
      'verified_sources_sha256':hashes,'report_sha256':sha256_file(out),
      'warning':'Certified search floors are NOT actual cutoffs. Source hours and algorithm require team approval.'}
    (args.out_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print('PASS: 125 patient score files, frozen folds, SHA256 and QC denominators',flush=True)
    print('PASS: exact A6 causal smoothing of generic training background; 15 proven search-floor bounds',flush=True)
    print(results[['outer_fold','target_fa_per_24h','qc_independent_islands',
                   'max_allowed_alarms','certified_first_possible_cutoff',
                   'search_tail_rows_upper_bound']].to_string(index=False),flush=True)
    print(f'SAVED: {out}',flush=True)
    if any(excursions.values()):
        print(f'NOTICE: small A6 smoothing roundoff outside [0,1] by fold: {excursions}. No scores changed; review before exact calibration.',flush=True)
    print('NO final thresholds chosen. NO protected T_k read.',flush=True)

if __name__=='__main__':
    main()
