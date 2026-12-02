#!/usr/bin/env python3
"""Portable, frozen generic-training A7 runner for one of folds 2, 3, 4.

Sindhya approved Folds 1-4 training-only calibration on 2026-11-14 after
Edward's full real-data Fold-0 deferred-exact parity PASS. No protected T_k
path is exposed by this CLI. Individual folds have separate output roots.

All outputs are REVIEW ONLY until Sindhya's independent spot-check/signoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
PINS = REPO / 'docs/a7_deferred_source_pins_REVIEW_ONLY.json'
FIELDS = ('archive', 'folds', 'fold_hours_audit', 'hours_csv',
          'audit_manifest', 'team_manifest', 'team_receipt', 'out_root')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def check_scientific_sources(repo=REPO, pins_path=PINS) -> dict:
    pins = json.loads(pins_path.read_text())
    if pins.get('schema') != 'A7_DEFERRED_SOURCE_PINS_v1':
        raise ValueError('Missing frozen parity source-pin declaration')
    checks = {**pins['scientific_source_sha256'], **pins.get('operational_dependencies_sha256', {})}
    for rel, expected in checks.items():
        path = repo / rel
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'STOP: Fold-0 parity source mismatch: {rel}')
    print('PASS: frozen scientific and calibration-utility SHA-256 hashes match the reviewed handoff')
    return pins


def config_paths(config_path: Path, repo=REPO) -> dict[str, Path]:
    config = json.loads(config_path.expanduser().resolve().read_text())
    if set(config) != set(FIELDS):
        raise ValueError(f'Config requires exactly these fields: {FIELDS}; no T_k fields allowed')
    paths = {k: Path(str(config[k])).expanduser().resolve() for k in FIELDS}
    out = paths['out_root']
    if out == repo or repo in out.parents:
        raise ValueError('STOP: output root must be outside the git repository')
    if not out.is_dir():
        raise FileNotFoundError('Create output root separately, outside repo: '+str(out))
    for k,p in paths.items():
        if k != 'out_root' and not p.is_file():
            raise FileNotFoundError(f'Missing local frozen input {k}: {p}')
    return paths


def fold_paths(paths: dict[str, Path], fold: int) -> tuple[Path,Path]:
    if fold not in (2, 3, 4):
        raise ValueError('Parallel team runner is restricted to Folds 2,3,4')
    return (paths['out_root'] / f'a7_fold{fold}_training_cache_REVIEW_ONLY',
            paths['out_root'] / f'a7_fold{fold}_deferred_work_REVIEW_ONLY')


def common(paths: dict[str, Path], fold: int) -> list[str]:
    cache,work = fold_paths(paths,fold)
    return [
        '--cache-dir', str(cache), '--work-dir', str(work),
        '--archive', str(paths['archive']), '--folds', str(paths['folds']),
        '--fold-hours-audit', str(paths['fold_hours_audit']),
        '--hours-csv', str(paths['hours_csv']),
        '--audit-manifest', str(paths['audit_manifest']), '--fold',str(fold),
        '--team-receipt',str(paths['team_receipt']),
        '--team-manifest',str(paths['team_manifest']),
    ]


def run(cmd: list[str]):
    print('RUN:', ' '.join(cmd[:3]), '[remaining validated arguments omitted]', flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def check_binding_and_provenance(paths):
    sys.path.insert(0,str(REPO/'scripts'))
    from a7_checkpointed_generic_fold_deferred_review import load_team_binding
    from a7_generic_certified_feasibility import load_provenance
    load_team_binding(paths['team_receipt'],paths['team_manifest'],paths['archive'])
    load_provenance(paths['archive'],paths['folds'],paths['fold_hours_audit'],
                    paths['hours_csv'],paths['audit_manifest'])
    print('PASS: generic score ZIP bound to 125-member team hash receipt and frozen inputs')


def inspect(paths,fold):
    cli=REPO/'scripts/a7_checkpointed_generic_fold_deferred_review.py'
    run([sys.executable,str(cli),'--stage','inspect',*common(paths,fold)])


def status(paths,fold):
    cache,work=fold_paths(paths,fold)
    print('Fold',fold,'cache:',cache,'exists:',cache.is_dir())
    print('Fold',fold,'work:',work,'exists:',work.is_dir())
    st=work/'search_state_NOT_FINAL.json'
    if st.is_file():
        obj=json.loads(st.read_text())
        print('checkpoint SHA256:',sha256(st),'status:',obj.get('status'))
        for k,t in sorted(obj.get('target_states',{}).items()):
            print('target',k,t.get('status'),'bound',t.get('bound_calls'),'exact',t.get('exact_calls'))
    print('candidate CSV:',(work/'generic_cutoffs_CANDIDATE_REVIEW_ONLY.csv').is_file())
    print('PROTECTED T_k: NOT PART OF THIS RUNNER')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('verify','preprocess','prepare','batch','status','audit'))
    ap.add_argument('--fold',type=int,choices=(2,3,4),required=True)
    ap.add_argument('--config',type=Path,required=True,help='Uncommitted local JSON with frozen source locations')
    ap.add_argument('--batches',type=int,default=1,help='bounded 250-step advances, 1..20')
    ap.add_argument('--max-exact',type=int,default=5000,help='per target, must be >=2500')
    ap.add_argument('--max-bound',type=int,default=50000,help='per target, must be >=25000')
    args=ap.parse_args(argv)
    if args.max_exact<2500 or args.max_bound<25000 or not 1<=args.batches<=20:
        ap.error('Budgets must be >= existing baseline; batches must be 1..20')
    check_scientific_sources()
    paths=config_paths(args.config)
    cache,work=fold_paths(paths,args.fold)
    if args.action=='status':
        status(paths,args.fold);return
    check_binding_and_provenance(paths)
    if args.action=='preprocess':
        if cache.exists():
            raise FileExistsError('STOP: training cache already exists, do not overwrite it: '+str(cache))
        run([sys.executable,str(REPO/'scripts/a7_generic_stream_preprocess_review.py'),
             '--archive',str(paths['archive']),'--folds',str(paths['folds']),
             '--fold-hours-audit',str(paths['fold_hours_audit']),
             '--hours-csv',str(paths['hours_csv']),
             '--audit-manifest',str(paths['audit_manifest']),
             '--out-dir',str(cache),'--fold',str(args.fold),'--full-fold','--max-patients','100'])
        return
    inspect(paths,args.fold)
    if args.action=='verify':
        print('PASS Fold',args.fold,'generic TRAINING cache verified; no new output created')
        return
    if args.action=='prepare':
        if work.exists():
            raise FileExistsError('STOP: Fold work directory already exists, never overwrite: '+str(work))
        run([sys.executable,str(REPO/'scripts/a7_checkpointed_generic_fold_deferred_review.py'),
             '--stage','prepare',*common(paths,args.fold),
             '--team-reviewed-calibration','--review-note',
             'Sindhya 2026-11-14 training-only Folds 1-4, after exact Fold 0 parity',
             '--sort-chunk-rows','1000000'])
        print('PASS: candidate index prepared; no thresholds released')
        return
    if args.action=='audit':
        run([sys.executable,str(REPO/'scripts/a7_deferred_parallel_audit.py'),
             '--fold',str(args.fold),'--work',str(work),'--cache',str(cache)])
        return
    if not (work/'candidate_index_REVIEW_ONLY.json').is_file():
        raise FileNotFoundError('STOP: run prepare first; new candidate index missing')
    out=work/'generic_cutoffs_CANDIDATE_REVIEW_ONLY.csv'
    cli=REPO/'scripts/a7_checkpointed_generic_fold_deferred_review.py'
    for i in range(1,args.batches+1):
        if out.exists():
            print('Candidate cutoff CSV exists; stopping before another search')
            break
        prior=work/'search_state_NOT_FINAL.json'
        opt=['--resume'] if prior.is_file() else []
        print(f'Fold {args.fold} batch {i}/{args.batches} | max_exact={args.max_exact} max_bound={args.max_bound}',flush=True)
        run([sys.executable,str(cli),'--stage','advance',*common(paths,args.fold),
             '--team-reviewed-calibration','--review-note',
             'Sindhya 2026-11-14 TRAINING ONLY; parity-gated deferred-exact',
             '--max-steps','250','--max-exact-checks-per-target',str(args.max_exact),
             '--max-bound-checks-per-target',str(args.max_bound),*opt])
        status(paths,args.fold)
    if out.is_file():
        print('REVIEW-ONLY output exists. Run audit and share with Sindhya for independent signoff.')


if __name__=='__main__':
    main()
