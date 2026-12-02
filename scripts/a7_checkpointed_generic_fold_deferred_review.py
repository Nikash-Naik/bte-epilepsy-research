#!/usr/bin/env python3
"""REVIEW-ONLY A7 fold cache audit, disk candidate prep and checkpointed search.

DO NOT run the prepare/advance stages until Sindhya/team has reviewed and
approved this new calibration workflow. Explicit flags are attestations,
not independently verifiable approvals. Never use protected T_k data here.
"""
from __future__ import annotations

import argparse
import json
import re
import math
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from a7_generic_certified_feasibility import load_provenance, load_reference
from a7_checkpointed_diskbacked_deferred_review import (
    open_full_cache, check_source_hashes, build_candidates, sha256,
    open_candidates, advance_search, STATE, FINAL_CSV
)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('inspect', 'prepare', 'advance'), required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--folds', type=Path, required=True)
    parser.add_argument('--fold-hours-audit', type=Path, required=True)
    parser.add_argument('--hours-csv', type=Path, required=True)
    parser.add_argument('--audit-manifest', type=Path, required=True)
    parser.add_argument('--fold', type=int, required=True, choices=range(5))
    parser.add_argument('--team-receipt', type=Path, required=True,
                        help='Output from a7_verify_team_event_hashes.py; not a test-score manifest')
    parser.add_argument('--team-manifest', type=Path, required=True,
                        help='Exact committed Sindhya SHA-256 JSON used to produce receipt')
    parser.add_argument('--team-reviewed-calibration', action='store_true')
    parser.add_argument('--review-note', type=str, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-steps', type=int, default=25)
    parser.add_argument('--max-bound-checks-per-target', type=int, default=25_000)
    parser.add_argument('--max-exact-checks-per-target', type=int, default=2_500)
    parser.add_argument('--max-rss-mib', type=int, default=2500)
    parser.add_argument('--min-free-gib', type=int, default=5)
    parser.add_argument('--sort-chunk-rows', type=int, default=1_000_000)
    args = parser.parse_args(argv)
    if args.stage != 'inspect' and (not args.team_reviewed_calibration
                                    or not args.review_note or not args.review_note.strip()):
        parser.error('Full-fold prepare/search requires recorded TEAM review, explicit --team-reviewed-calibration and --review-note')
    if args.resume and args.stage != 'advance':
        parser.error('--resume applies only to checkpointed search advance')
    if args.min_free_gib < 5 or args.max_rss_mib < 256:
        parser.error('Unsafe free-disk or RAM limits')
    return args



SHA64 = re.compile(r"[0-9a-f]{64}\Z")

def load_team_binding(receipt_path: Path, manifest_path: Path, archive: Path):
    """Bind the exact verified 125-member audit receipt to candidate, state, final outputs.

    Does NOT claim an independently verified original raw file; the earlier
    hash-verifier must have generated this receipt, and its hash must match
    both the committed team manifest and the current frozen ZIP bytes.
    """
    for p in (receipt_path, manifest_path, archive):
        if not p.is_file():
            raise FileNotFoundError(f"Missing team hash-binding input: {p}")
    doc = json.loads(receipt_path.read_text())
    members = doc.get('generic_member_sha256')
    if (doc.get('schema') != 'A7_SINDHYA_EVENT_INPUT_HASH_BINDING_REVIEW_v1'
        or doc.get('status') != 'ALL_125_GENERIC_ZIP_MEMBERS_SHA256_MATCH_TEAM_MANIFEST'
        or doc.get('verified_generic_member_count') != 125
        or not isinstance(members, dict) or len(members) != 125
        or not all(isinstance(k,str) and k.startswith('generic_trainfold_scores/')
                   and k.endswith('.parquet') and isinstance(v,str)
                   and SHA64.fullmatch(v) for k,v in members.items())
        or doc.get('protected_Tk_scored') is not False):
        raise ValueError('Invalid or incomplete 125-member verification receipt')
    manifest_digest = sha256(manifest_path)
    archive_digest = sha256(archive)
    if (doc.get('team_manifest_sha256') != manifest_digest
        or doc.get('archive_sha256') != archive_digest):
        raise ValueError('Team hash receipt no longer matches manifest and frozen archive')
    # The 125 per-member digests are transitively committed by the receipt hash.
    # Do not save its full mapping in the frequently updated checkpoint state.
    return {'team_receipt_sha256': sha256(receipt_path),
            'team_manifest_sha256': manifest_digest,
            'generic_archive_sha256': archive_digest,
            'verified_generic_member_count': 125,
            'pk_file_sha256': doc.get('pk_file_sha256') if doc.get('pk_matches_team_hash') is True else None}


def independent_union_seconds(cache):
    """Union of QC-valid, background-only 2s windows within each patient/run.

    All run boundaries already verified. Each run has ascending, non-duplicate
    start times; sum min(2, inter-start gap), plus first 2s window.
    Runs are independent and are not unioned across patients/recordings.
    """
    covered = []
    for i in range(len(cache.offsets)-1):
        a, b = int(cache.offsets[i]), int(cache.offsets[i+1])
        starts = cache.starts[a:b]
        if len(starts):
            covered.append(2.0 + float(np.minimum(np.diff(starts), 2.0).sum(dtype=np.float64)))
    return math.fsum(covered)


def main(argv=None):
    args = parse(argv)
    binding = load_team_binding(args.team_receipt, args.team_manifest, args.archive)
    sources = [args.archive, args.folds, args.fold_hours_audit,
               args.hours_csv, args.audit_manifest]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f'Missing frozen source: {path}')
    # Re-verify prior frozen archive audit; no T_k paths are accepted anywhere.
    load_provenance(args.archive, args.folds, args.fold_hours_audit,
                    args.hours_csv, args.audit_manifest)
    assignments, reference = load_reference(args.folds, args.fold_hours_audit, args.hours_csv)
    expected = {pid for pid, heldout in assignments.items() if heldout != args.fold}
    cache = open_full_cache(args.cache_dir, expected_fold=args.fold,
                            expected_patients=expected)
    check_source_hashes(cache, sources)
    ref = reference[args.fold]
    if cache.manifest['background_rows_written'] != ref['background_rows']:
        raise ValueError('Full-fold background row count differs from frozen QC reference')
    seconds_independent = independent_union_seconds(cache)
    seconds_reference = float(ref['seconds'])
    if not math.isclose(seconds_independent, seconds_reference, abs_tol=0.01, rel_tol=0):
        raise ValueError(f'Independently reconstructed union hours differ: '
                         f'{seconds_independent/3600:.12f} vs {seconds_reference/3600:.12f}')
    hours = seconds_reference / 3600.0
    print(f'PASS independent interval union: {seconds_independent/3600:.9f} h '
          f'(frozen QC reference {hours:.9f} h)', flush=True)
    print(f'PASS full frozen TRAINING fold {args.fold}: {len(expected)} patients, '
          f'{len(cache.scores):,} background rows, {hours:.8f} audited hours. '
          'NO protected T_k.', flush=True)
    if args.stage == 'inspect':
        print('INSPECTION ONLY. No thresholds, candidates or checkpoint created.')
        return
    if args.stage == 'prepare':
        info = build_candidates(cache, args.work_dir,
                                team_hash_binding=binding,
                                chunk_rows=args.sort_chunk_rows,
                                min_free_bytes=args.min_free_gib * 1024**3)
        print(f"PREPARED review-only exact candidate index: {info['candidate_count']:,} cutoffs. "
              'No thresholds selected.', flush=True)
        return
    candidates, index = open_candidates(cache, args.work_dir, team_hash_binding=binding)
    state = advance_search(cache, candidates, index, args.work_dir,
                           calibration_hours=hours, max_steps=args.max_steps,
                           max_rss_mib=args.max_rss_mib, resume=args.resume,
                           max_bound_checks_per_target=args.max_bound_checks_per_target,
                           max_exact_checks_per_target=args.max_exact_checks_per_target,
                           team_hash_binding=binding)
    print(f"Checkpoint status: {state['status']}; "
          f"state={args.work_dir / STATE}", flush=True)
    if state['all_targets_final']:
        print(f'Review-only candidate handoff: {args.work_dir / FINAL_CSV}. '
              'NOT approved. Never score protected T_k without separate authorization.')
    else:
        print('INCOMPLETE: no calibration CSV issued; resume only from this verified checkpoint.')


if __name__ == '__main__':
    main()
