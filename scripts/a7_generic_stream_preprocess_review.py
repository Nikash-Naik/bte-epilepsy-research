#!/usr/bin/env python3
"""A7 streaming generic-training score preprocessing, REVIEW ONLY.

Creates compact disk-backed float64 start/smoothed arrays without concatenating
all patient frames in RAM. One patient's source Parquet is read at a time.

IMPORTANT: This program NEVER calibrates thresholds, returns no generic cutoff,
and NEVER accesses protected test/T_k windows. The default is a one-training-
patient smoke test, not a statistically valid calibration sample. No research
results or primary scoring can be derived from its partial output.

The code is a separate, opt-in local preprocessing utility. Do not replace
approved A7 code or submit it to PR #11 without research team review.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from event_scorer import RunWindows, smooth_run  # exact repository D9
from a7_generic_certified_feasibility import (
    SCORE_PREFIX, FROZEN_COMMIT, load_provenance, load_reference, sha256_file
)

F64_BYTES = 8
MIN_FREE_GIB = 5
MAX_MEMBER_MIB = 256


@dataclass
class WriteStats:
    patients: int = 0
    rows: int = 0
    runs: int = 0


def validate_and_smooth(frame: pd.DataFrame, pid: str, heldout: int,
                        fold: int, max_patient_rows: int):
    """Yields (run_name, starts, smoothed) using the same A7 input rules."""
    if fold == heldout:
        raise ValueError(f'{pid}: cannot use held-out patient in fold {fold} calibration')
    available = tuple(k for k in range(5) if k != heldout)
    expected = {'run', 'start_s', 'label'} | {f'generic_fold{k}' for k in available}
    if set(frame.columns) != expected:
        raise ValueError(f'{pid}: unexpected Parquet columns')
    if len(frame) > max_patient_rows:
        raise MemoryError(f'{pid}: {len(frame)} input rows exceed safety limit {max_patient_rows}')
    if frame.label.isna().any() or not frame.label.isin([0, 1]).all() or frame.run.isna().any():
        raise ValueError(f'{pid}: invalid run or label')
    background = frame.loc[frame.label.eq(0)]
    for run, part in background.groupby('run', sort=True):
        st = part.start_s.to_numpy(dtype=np.float64)
        score = part[f'generic_fold{fold}'].to_numpy(dtype=np.float64)
        key = f'{pid}::{run}'
        if (not np.isfinite(st).all() or (np.diff(st) <= 0).any() or
            not np.isfinite(score).all() or (score < 0).any() or (score > 1).any()):
            raise ValueError(f'{key}: invalid background timestamps or probabilities')
        start, smooth = smooth_run(RunWindows(st, score))
        if len(start) != len(smooth) or not np.isfinite(smooth).all():
            raise AssertionError(f'{key}: D9 output misaligned or nonfinite')
        if ((smooth < 0) | (smooth > 1)).any():
            raise ValueError(f'{key}: D9 floating excursion outside [0,1]; review before processing')
        yield str(run), np.asarray(start, dtype=np.float64), np.asarray(smooth, dtype=np.float64)


def write_one_patient(frame: pd.DataFrame, pid: str, heldout: int, fold: int,
                      max_patient_rows: int, starts_out, smoothed_out,
                      runs_out, stats: WriteStats):
    """Write entire patient after complete validation; no in-RAM fold accumulation."""
    # Prevent partial patient writes on validation errors (full patient only).
    blocks = list(validate_and_smooth(frame, pid, heldout, fold, max_patient_rows))
    for run, start, smooth in blocks:
        if not len(start):
            continue
        start.tofile(starts_out)
        smooth.tofile(smoothed_out)
        metadata = {'patient_id': pid, 'run': run,
                    'start_index_inclusive': stats.rows,
                    'stop_index_exclusive': stats.rows + len(start)}
        runs_out.write(json.dumps(metadata, sort_keys=True) + '\n')
        stats.runs += 1
        stats.rows += len(start)
    stats.patients += 1


def verify_meta(z: ZipFile, assigned):
    names = set(z.namelist())
    expected = {SCORE_PREFIX + p + '.parquet' for p in assigned}
    parquet = {p for p in names if p.endswith('.parquet')}
    if parquet != expected:
        raise ValueError('Frozen training-score archive patient filenames mismatch')
    meta = json.loads(z.read(SCORE_PREFIX + 'meta.json'))
    if (meta.get('prereg_tag') != 'prereg-v1.1' or
        meta.get('prereg_tag_commit') != FROZEN_COMMIT or
        meta.get('n_patients') != 125 or
        int(meta.get('n_rows', -1)) != 41_488_875 or
        meta.get('strict') is not False or meta.get('montage') is not True):
        raise ValueError('Frozen training-score archive metadata mismatch')


def check_budget(out_dir: Path, min_free_gib: int = MIN_FREE_GIB):
    parent = out_dir.parent
    if not parent.is_dir():
        raise FileNotFoundError(f'Output parent directory missing: {parent}')
    free = shutil.disk_usage(parent).free
    if free < min_free_gib * (1024**3):
        raise OSError(f'Available disk {free/(1024**3):.2f} GiB below {min_free_gib} GiB guard')
    if out_dir.exists():
        raise FileExistsError(f'Refusing output overwrite: {out_dir}')


def process_archive(archive: Path, assigned: dict, fold: int, out_dir: Path,
                    max_patients: int, max_member_mib: int,
                    max_patient_rows: int, expected_bg_rows: int,
                    manifest_inputs: dict):
    import pyarrow.parquet as pq
    target = [(p, assigned[p]) for p in sorted(assigned) if assigned[p] != fold]
    if len(target) != 100 or not (1 <= max_patients <= 100):
        raise ValueError('Frozen folds or patient count mismatch')
    complete = max_patients == 100
    # Directory deliberately remains labeled incomplete unless entire pass succeeds.
    out_dir.mkdir(mode=0o700)
    (out_dir / 'INCOMPLETE_NOT_A_CALIBRATION.txt').write_text(
        'INCOMPLETE REVIEW-ONLY preprocessing. No cutoffs; do not score T_k.\n')
    stats = WriteStats()
    starts_file = out_dir / 'start_seconds_f64.bin'
    scores_file = out_dir / 'd9_smoothed_generic_f64.bin'
    run_file = out_dir / 'run_offsets.jsonl'
    try:
        with ZipFile(archive) as z, starts_file.open('wb') as sf, \
                scores_file.open('wb') as pf, run_file.open('w') as rf:
            verify_meta(z, assigned)
            for pid, heldout in target[:max_patients]:
                member = SCORE_PREFIX + pid + '.parquet'
                info = z.getinfo(member)
                if info.file_size > max_member_mib * (1024**2):
                    raise MemoryError(f'{pid}: Parquet is larger than {max_member_mib} MiB')
                frame = pq.ParquetFile(BytesIO(z.read(member))).read().to_pandas()
                write_one_patient(frame, pid, heldout, fold, max_patient_rows,
                                  sf, pf, rf, stats)
                del frame
                if stats.patients % 10 == 0 or stats.patients == max_patients:
                    print(f'Fold {fold}: streamed {stats.patients}/{max_patients} patient files, '
                          f'{stats.rows:,} background rows', flush=True)
                if stats.patients % 10 == 0:
                    if shutil.disk_usage(out_dir).free < MIN_FREE_GIB * (1024**3):
                        raise OSError('Disk safety threshold reached; stopped preprocessing')
        if stats.rows * F64_BYTES != starts_file.stat().st_size or \
           stats.rows * F64_BYTES != scores_file.stat().st_size:
            raise AssertionError('Binary score file size disagrees with number of rows')
        if complete and stats.rows != expected_bg_rows:
            raise AssertionError('Full-fold QC row count differs from frozen audit')
        manifest = {
            'kind': 'A7_GENERIC_STREAMED_BACKGROUND_REVIEW_ONLY',
            'fold': fold, 'training_patients_processed': stats.patients,
            'training_patients_expected': 100,
            'background_rows_written': stats.rows,
            'expected_full_background_rows': expected_bg_rows,
            'runs_written': stats.runs,
            'full_frozen_training_fold': bool(complete),
            'no_thresholds_calculated': True,
            'protected_Tk_accessed': False,
            'status': 'PREPROCESSING_ONLY_FULL_FOLD_NOT_CALIBRATED' if complete else 'PARTIAL_SMOKE_ONLY_NOT_CALIBRATED',
            'calibration_hours': None,
            'frozen_input_sha256': manifest_inputs,
            'outputs_sha256': {p.name: sha256_file(p) for p in (starts_file,scores_file,run_file)},
            'numerical_dtype': 'float64',
            'run_offsets_encoding': 'half-open',
        }
        (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        (out_dir / 'INCOMPLETE_NOT_A_CALIBRATION.txt').unlink()
        print('PASS: disk-backed D9 generic training scores written. NO cutoffs chosen. NO T_k accessed.', flush=True)
        return manifest
    except Exception:
        print(f'Preprocessing failed; inspect incomplete directory: {out_dir}', file=sys.stderr)
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('archive','folds','fold-hours-audit','hours-csv','audit-manifest','out-dir'):
        ap.add_argument('--'+key, type=Path, required=True)
    ap.add_argument('--fold', type=int, required=True, choices=range(5))
    ap.add_argument('--max-patients', type=int, default=1,
                    help='Default ONE-patient smoke only. Set 100 only after team review.')
    ap.add_argument('--max-member-mib', type=int, default=MAX_MEMBER_MIB)
    ap.add_argument('--max-patient-rows', type=int, default=2_000_000)
    ap.add_argument('--full-fold', action='store_true', help='Explicit full-fold opt-in; not for initial smoke test')
    args = ap.parse_args(argv)
    if args.max_patients < 1 or args.max_patients > 100 or \
       args.max_member_mib < 1 or args.max_patient_rows < 1:
        ap.error('Invalid safety limit')
    if args.full_fold != (args.max_patients == 100):
        ap.error('Full fold requires BOTH --max-patients 100 and --full-fold; smoke must omit --full-fold')
    for path in (args.archive,args.folds,args.fold_hours_audit,args.hours_csv,args.audit_manifest):
        if not path.is_file():
            ap.error(f'Missing frozen input: {path}')
    check_budget(args.out_dir)
    # Verifies frozen archive hash, folds hash, and QC manifest before any reading/writing.
    load_provenance(args.archive,args.folds,args.fold_hours_audit,args.hours_csv,args.audit_manifest)
    assigned, ref = load_reference(args.folds,args.fold_hours_audit,args.hours_csv)
    input_sha = {p.name: sha256_file(p) for p in
                 (args.archive,args.folds,args.fold_hours_audit,args.hours_csv,args.audit_manifest)}
    print('PASS: previously-audited archive SHA256 and frozen fold hours metadata', flush=True)
    process_archive(args.archive,assigned,args.fold,args.out_dir,args.max_patients,
                    args.max_member_mib,args.max_patient_rows,ref[args.fold]['background_rows'],input_sha)


if __name__ == '__main__':
    main()
