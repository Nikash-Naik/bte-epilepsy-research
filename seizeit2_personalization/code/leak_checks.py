"""Fail-closed SeizeIT2 split and window leakage validation.

Run before scoring. A PASS applies only to the supplied, complete fit manifest;
training code must emit a row for every consumed window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import seizeit2_protocol as P
import make_folds as M

PASS, FAIL, SKIP = 'PASS', 'FAIL', 'SKIP'
SPLIT_FILES = ('folds.csv', 'periods_k.csv', 'donors.csv')
ROLES = {'train', 'tune', 'cutoff'}


def _require(df, cols, name):
    missing = set(cols) - set(df.columns)
    assert not missing, f'{name}: missing columns {sorted(missing)}'


def _overlap(windows, intervals, keys=('run',)):
    """Return windows overlapping intervals with strict half-open [start,end) semantics."""
    if windows.empty or intervals.empty:
        return windows.iloc[0:0].copy()
    return windows.loc[windows.index.isin(_overlap_ids(windows, intervals, keys))].copy()


def _overlap_ids(windows, intervals, keys):
    a = windows.reset_index().rename(columns={'index': '__row_index'})
    b = a.merge(intervals, on=list(keys), how='inner')
    return b.loc[(b.t0_s < b.hi_s) & (b.t1_s > b.lo_s), '__row_index'].unique()


def _validate(folds, periods, donors, fits):
    _require(folds, ['patient_id', 'fold'], 'folds')
    _require(periods, ['patient_id', 'k', 'gap_h', 'eligible', 'pers_last_run', 'test_first_run'], 'periods')
    _require(donors, ['patient_id', 'k', 'seed', 'donor_id'], 'donors')
    _require(fits, ['fit_id', 'test_patient', 'k', 'variant', 'role', 'source', 'patient_id', 'run',
                    't0_s', 't1_s', 'is_seizure', 'seed', 'outer_fold', 'qc_ok'], 'fits')
    assert folds.patient_id.is_unique, 'duplicate fold patient'
    assert not folds[['patient_id', 'fold']].isna().any().any(), 'missing fold assignments'
    assert periods[['patient_id', 'k', 'gap_h']].duplicated().sum() == 0, 'duplicate period'
    assert donors[['patient_id', 'k', 'seed']].duplicated().sum() == 0, 'duplicate donor'
    assert not fits[['fit_id', 'test_patient', 'role', 'source', 'patient_id', 'run', 't0_s', 't1_s']].isna().any().any(), 'missing fit fields'
    assert fits.role.isin(ROLES).all(), 'unknown manifest role'
    assert fits.source.isin(['generic', 'own', 'donor']).all(), 'unknown manifest source'
    assert (fits.t0_s >= 0).all() and (fits.t1_s > fits.t0_s).all(), 'invalid window bounds'
    ids = set(folds.patient_id)
    assert set(fits.patient_id).issubset(ids) and set(fits.test_patient).issubset(ids), 'unknown fit patient'


def _check_1(folds, fits):
    fo = folds.set_index('patient_id').fold.to_dict()
    for x in fits[fits.source == 'generic'].itertuples():
        assert fo[x.patient_id] != fo[x.test_patient], f'generic same-fold leak: {x.test_patient}, {x.patient_id}'


def _check_2(rec, periods, fits):
    for x in fits[fits.source == 'own'].itertuples():
        # A tuning patient may be used only within their own P_k, never in the gap/test.
        assert x.patient_id == x.test_patient, 'own source must match test_patient'
        if int(x.k) not in P.KS:
            raise AssertionError('invalid k for own window')
        r = P.patient_recordings(rec, x.patient_id)
        s = _seizures_cache[x.patient_id]
        pp = P.personalization_period(r, s, int(x.k))
        assert pp is not None, 'no P_k for own window'
        assert int(x.run) <= pp[0], f'gap/test window used in {x.role}: {x.test_patient}, run {x.run}'
        rr = r[r.run == int(x.run)]
        assert len(rr) == 1 and x.t1_s <= float(rr.duration_s.iloc[0]), 'window outside recording'


def _check_3(rec, sz, folds, donors, fits):
    fo = folds.set_index('patient_id').fold.to_dict()
    donor_map = {(r.patient_id, int(r.k), int(r.seed)): r.donor_id for r in donors.itertuples()}
    for r in donors.itertuples():
        if pd.isna(r.donor_id) or r.donor_id == '':
            continue
        assert r.donor_id in fo and r.patient_id in fo, 'unknown donor or recipient'
        assert r.donor_id != r.patient_id and fo[r.donor_id] != fo[r.patient_id], 'same-fold donor'
        assert len(P.patient_seizures(sz, r.donor_id)) >= int(r.k), 'donor lacks k seizures'
        own = P.patient_recordings(rec, r.patient_id)
        dr = P.patient_recordings(rec, r.donor_id)
        os = P.patient_seizures(sz, r.patient_id)
        ds = P.patient_seizures(sz, r.donor_id)
        op, dp = P.personalization_period(own, os, int(r.k)), P.personalization_period(dr, ds, int(r.k))
        assert op is not None and dp is not None, 'missing donor/recipient personalization period'
        assert len(set(own[own.run <= op[0]].montage)) == 1, 'recipient montage inconsistent'
        assert len(set(dr[dr.run <= dp[0]].montage)) == 1, 'donor montage inconsistent'
        assert own.montage.iloc[0] == dr.montage.iloc[0], 'donor montage mismatch'
    for x in fits[fits.source == 'donor'].itertuples():
        assert x.variant == 'other_patient' and x.role == 'train', 'donor used in forbidden role/variant'
        assert pd.notna(x.seed), 'donor seed missing'
        key = (x.test_patient, int(x.k), int(x.seed))
        assert key in donor_map and donor_map[key] == x.patient_id, 'unassigned donor window'
        seizures = P.patient_seizures(sz, x.patient_id)
        first = seizures[seizures.seizure_no <= int(x.k)]
        assert bool(x.is_seizure), 'donor must supply seizure windows'
        assert any(int(z.run) == int(x.run) and x.t0_s < z.onset_s + z.duration_s and x.t1_s > z.onset_s
                   for z in first.itertuples()), 'donor window not among first k seizures'
        assert not any(int(z.run) == int(x.run) and x.t0_s < z.onset_s + z.duration_s and x.t1_s > z.onset_s
                       for z in seizures[seizures.seizure_no > int(x.k)].itertuples()), 'donor window overlaps later seizure'


def _check_4(rec, sz, folds, periods):
    expected = M.build_periods(rec, sz)
    assert set(folds.patient_id) == set(rec.patient_id), 'fold coverage incomplete'
    assert len(folds) == len(rec.patient_id.unique()), 'wrong fold count'
    assert set(folds.fold) == set(range(P.N_FOLDS)), 'fold labels incorrect'
    assert set(map(tuple, periods[['patient_id', 'k', 'gap_h']].to_numpy())) == set(map(tuple, expected[['patient_id', 'k', 'gap_h']].to_numpy())), 'period coverage incomplete'
    cols = list(expected.columns)
    a = periods[cols].sort_values(['patient_id', 'k', 'gap_h']).reset_index(drop=True)
    b = expected[cols].sort_values(['patient_id', 'k', 'gap_h']).reset_index(drop=True)
    pd.testing.assert_frame_equal(a.fillna(''), b.fillna(''), check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-9)
    for x in periods[periods.eligible].itertuples():
        r = P.patient_recordings(rec, x.patient_id)
        s = P.patient_seizures(sz, x.patient_id)
        pers_runs = r[r.run <= int(x.pers_last_run)]
        assert not pers_runs.empty, 'missing personalization recordings'
        in_p = s[s.run <= int(x.pers_last_run)].merge(
            r[['run', 'start_h']], on='run', how='left', validate='many_to_one'
        )
        assert not in_p.empty, 'missing personalization seizures'
        last_seizure_end_h = float((
            in_p.start_h + (in_p.onset_s + in_p.duration_s) / 3600.0
        ).max())
        expected_start_h = max(float(x.pers_end_h), last_seizure_end_h + float(x.gap_h))
        assert abs(float(x.test_start_h) - expected_start_h) <= 1e-8, 'incorrect test start / gap anchor'
        assert float(x.test_start_h) + 1e-9 >= last_seizure_end_h + float(x.gap_h), 'gap too short'
        assert float(x.test_start_h) + 1e-9 >= float(x.pers_end_h), 'test overlaps personalization period'
        assert int(x.test_first_run) > int(x.pers_last_run), 'overlapping P and T runs'
        first_test = r[r.run == int(x.test_first_run)]
        assert len(first_test) == 1, 'test first run missing'
        first_test = first_test.iloc[0]
        assert float(first_test.start_h) <= float(x.test_start_h) + 1e-8, 'test starts before first test run'
        assert float(first_test.end_h) > float(x.test_start_h), 'test boundary outside first test run'
        if hasattr(x, 'test_first_run_offset_s'):
            expected_offset = (float(x.test_start_h) - float(first_test.start_h)) * 3600.0
            assert abs(float(x.test_first_run_offset_s) - expected_offset) <= 1e-5, 'incorrect test offset'
        test_runs = r[r.end_h > float(x.test_start_h) + 1e-9]
        assert len(set(pers_runs.montage) | set(test_runs.montage)) == 1, 'montage changed across periods'
        assert float(x.test_end_h) > float(x.test_start_h), 'empty test period'


def _check_5(folds, fits):
    fo = folds.set_index('patient_id').fold.to_dict()
    for x in fits[fits.role == 'tune'].itertuples():
        assert pd.notna(x.outer_fold), 'tuning row lacks outer_fold'
        assert fo[x.patient_id] != int(x.outer_fold), 'held-out outer fold used for tuning'
        assert fo[x.test_patient] != int(x.outer_fold), 'held-out target used for tuning'
        if x.source == 'generic':
            assert fo[x.patient_id] != fo[x.test_patient], 'same-fold generic tuning'


def _check_6(rec, sz, fits):
    for x in fits.itertuples():
        assert bool(x.qc_ok), f'QC-failed window used: {x.fit_id}'
        r = P.patient_recordings(rec, x.patient_id)
        rr = r[r.run == int(x.run)]
        assert len(rr) == 1 and x.t1_s <= float(rr.duration_s.iloc[0]), 'invalid recording/window'
        if x.source != 'own':
            continue
        s = P.patient_seizures(sz, x.patient_id)
        mask = P.masked_intervals(r, s, int(x.k))
        assert not any(int(z.run) == int(x.run) and x.t0_s < z.hi_s and x.t1_s > z.lo_s
                       for z in mask.itertuples()), 'masked seizure interval used'
        first = s[s.seizure_no <= int(x.k)]
        overlaps_first = any(int(z.run) == int(x.run) and x.t0_s < z.onset_s + z.duration_s and x.t1_s > z.onset_s
                             for z in first.itertuples())
        if x.variant == 'background_only':
            assert not bool(x.is_seizure) and not overlaps_first, 'seizure in background-only variant'
        if bool(x.is_seizure):
            assert x.variant == 'personalized' and overlaps_first, 'unauthorized own seizure window'
        else:
            assert not overlaps_first, 'seizure mislabeled as background'


def _check_7(periods, pilot):
    if pilot is None:
        return SKIP, 'pilot patient IDs not supplied; overlap unverified'
    primary = set(periods[(periods.k == P.PRIMARY_K) & (periods.gap_h == P.PRIMARY_GAP_H) & periods.eligible].patient_id)
    overlap = primary.intersection(set(pilot))
    assert not overlap, f'pilot/primary overlap: {sorted(overlap)}'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(splits, path=None):
    splits = Path(splits)
    output = Path(path) if path else splits / 'sha256_manifest.json'
    assert all((splits / f).is_file() for f in SPLIT_FILES), 'missing split file'
    output.write_text(json.dumps({f: _sha(splits / f) for f in SPLIT_FILES}, indent=2) + '\n')
    return output


def check_8_manifest(splits, path=None):
    splits = Path(splits)
    manifest = Path(path) if path else splits / 'sha256_manifest.json'
    if not manifest.exists():
        return SKIP, 'no frozen split hash manifest yet'
    try:
        expected = json.loads(manifest.read_text())
        assert set(expected) == set(SPLIT_FILES), 'incomplete hash manifest'
        for f in SPLIT_FILES:
            assert (splits / f).is_file(), f'missing {f}'
            assert _sha(splits / f) == expected[f], f'{f} differs from frozen hash'
        return PASS, 'split hashes match'
    except (AssertionError, ValueError, OSError) as exc:
        return FAIL, str(exc)


def run_all(rec, sz, splits, fits, pilot=None, manifest=None):
    """Return ordered {check_name: (PASS|FAIL|SKIP, explanation)}."""
    splits = Path(splits)
    try:
        folds = pd.read_csv(splits / 'folds.csv')
        periods = pd.read_csv(splits / 'periods_k.csv')
        donors = pd.read_csv(splits / 'donors.csv', keep_default_na=False)
        _validate(folds, periods, donors, fits)
    except Exception as exc:
        return {f'{i} validation': (FAIL, f'input invalid: {exc}') for i in range(1, 9)}
    global _seizures_cache
    _seizures_cache = {pid: P.patient_seizures(sz, pid) for pid in rec.patient_id.unique()}
    checks = [
        ('1 generic-fold isolation', lambda: _check_1(folds, fits)),
        ('2 test-period exclusion', lambda: _check_2(rec, periods, fits)),
        ('3 donor isolation', lambda: _check_3(rec, sz, folds, donors, fits)),
        ('4 period integrity', lambda: _check_4(rec, sz, folds, periods)),
        ('5 tuning isolation', lambda: _check_5(folds, fits)),
        ('6 masking and QC', lambda: _check_6(rec, sz, fits)),
        ('7 pilot separation', lambda: _check_7(periods, pilot)),
    ]
    result = {}
    for name, fn in checks:
        try:
            outcome = fn()
            result[name] = outcome if isinstance(outcome, tuple) else (PASS, 'passed')
        except Exception as exc:
            result[name] = (FAIL, str(exc))
    result['8 frozen hashes'] = check_8_manifest(splits, manifest)
    return result


def main():
    parser = argparse.ArgumentParser(description='Validate SeizeIT2 data leakage safeguards')
    parser.add_argument('--recordings', required=True)
    parser.add_argument('--seizures', required=True)
    parser.add_argument('--splits', required=True)
    parser.add_argument('--fits', required=True, help='complete consumed-window manifest CSV')
    parser.add_argument('--pilot-ids', help='CSV with patient_id column')
    parser.add_argument('--manifest', help='frozen SHA256 manifest JSON')
    args = parser.parse_args()
    rec, sz = P.load_inputs(args.recordings, args.seizures)
    fits = pd.read_csv(args.fits)
    pilot = pd.read_csv(args.pilot_ids).patient_id.tolist() if args.pilot_ids else None
    results = run_all(rec, sz, args.splits, fits, pilot, args.manifest)
    for name, (status, msg) in results.items():
        print(f'{status:4} {name}: {msg}')
    if any(status == FAIL for status, _ in results.values()):
        raise SystemExit(1)
    if any(status == SKIP for status, _ in results.values()):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
