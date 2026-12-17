#!/usr/bin/env python3
"""DRAFT integration for SeizeIT2 A7 primary (k=3, 6 h) event scoring.

No threshold fitting or tuning. Uses existing src.event_scorer.score_runs.
IMPORTANT: The secondary QC-valid interval-union policy used here requires
explicit team acceptance before any protected scoring. Do not run protected
scores until this script, input hashes and the commit are reviewed/pinned.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

PRIMARY_K = 3
PRIMARY_GAP_H = 6
PATIENTS = 43
TARGETS = (1, 2, 5)
PK_COLUMNS = ("generic", "personalized", "background_only", "other_patient_s0", "other_patient_s1")
VARIANT_COLUMNS = ("generic", "personalized", "background_only", "other_patient_s0", "other_patient_s1", "threshold_only")
EXPECTED_SHA256 = {
    "scores": "d78ddda1b3e93a163659744459ebcb9c47b604464dc7664a6457c2fd50375641",
    "periods": "e19ab571aea93afef7d8067441ed67588c0a8eb0978a7809527854af97e1319c",
    "pk": "1998a70eaffd59d956ce5605f2b4b8a2d7a0a51a91cb7fded677a91758de5220",
    "generic": "117b57bea92c044909782893d2035911be5fcef7ab8a286597032aaa15b681b8",
}
SCORES_HEADER = ["run", "start_s", "label", "patient_id", *PK_COLUMNS]
RESULT_FIELDS = [
    "patient_id", "fold", "variant", "target_fa_per_24h",
    "n_seizures", "n_seizures_fully_dropped", "n_detected", "sensitivity",
    "sensitivity_seen_only", "n_false_alarms", "n_neutral_straddle_alarms",
    "test_hours", "usable_test_hours", "fa_per_24h", "fa_per_24h_usable",
    "cutoff", "cutoff_source",
]


def file_sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            d.update(block)
    return d.hexdigest()


def git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"Git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout.strip()


def paths(repo: Path, args) -> dict[str, Path]:
    return {
        "scores": args.scores.resolve(),
        "periods": (repo / "seizeit2_personalization/splits_exact/periods_k.csv").resolve(),
        "pk": args.pk.resolve(),
        "generic": args.generic.resolve(),
        "folds": (repo / "seizeit2_personalization/splits_exact/folds.csv").resolve(),
        "recordings": (repo / "seizeit2_personalization/data_summary/recordings_exact.csv").resolve(),
        "seizures": (repo / "seizeit2_personalization/data_summary/seizures.csv").resolve(),
        "scorer": (repo / "src/event_scorer.py").resolve(),
        "postproc": (repo / "src/alarm_postprocessing.py").resolve(),
        "runner": Path(__file__).resolve(),
    }


def require_primary(periods: pd.DataFrame) -> pd.DataFrame:
    for c in ["patient_id", "k", "gap_h", "eligible", "test_first_run", "test_last_run",
              "test_first_run_offset_s", "test_start_h", "test_end_h", "n_test_seizures"]:
        if c not in periods.columns:
            raise ValueError(f"Missing frozen periods column: {c}")
    eligible = periods.eligible.astype(str).str.lower().isin(("true", "1", "yes"))
    p = periods[(periods.k == PRIMARY_K) & (periods.gap_h == PRIMARY_GAP_H) & eligible].copy()
    if len(p) != PATIENTS or p.patient_id.nunique() != PATIENTS:
        raise ValueError(f"Expected {PATIENTS} distinct eligible primary rows, got {len(p)}")
    if (p.test_end_h <= p.test_start_h).any():
        raise ValueError("Invalid test hours")
    return p


def validate_cutoffs(pk: pd.DataFrame, generic: pd.DataFrame, patients: set[str]) -> tuple[dict, dict]:
    fields = {"patient_id", "score_column", "target_fa_per_24h", "cutoff", "cutoff_source"}
    if not fields.issubset(pk.columns):
        raise ValueError(f"P_k cutoff file missing {fields - set(pk.columns)}")
    if len(pk) != 645:
        raise ValueError(f"Expected 645 P_k rows; found {len(pk)}")
    if set(pk.patient_id.astype(str)) != patients:
        raise ValueError("P_k cutoff patients do not match primary cohort")
    look_pk = {}
    for r in pk.itertuples(index=False):
        k = (str(r.patient_id), str(r.score_column), int(r.target_fa_per_24h))
        if k in look_pk or k[1] not in PK_COLUMNS or k[2] not in TARGETS:
            raise ValueError(f"Duplicate or unexpected P_k cutoff: {k}")
        c = float(r.cutoff)
        if not np.isfinite(c) or not 0 <= c <= 1:
            raise ValueError(f"Invalid P_k cutoff {k}")
        look_pk[k] = (c, str(r.cutoff_source))
    expected = {(p, v, t) for p in patients for v in PK_COLUMNS for t in TARGETS}
    if set(look_pk) != expected:
        raise ValueError("Missing P_k cutoff combinations")

    fields = {"fold", "target_fa_per_24h", "cutoff_exact"}
    if not fields.issubset(generic.columns) or len(generic) != 15:
        raise ValueError("Invalid 15-row generic cutoff table")
    look_generic = {}
    for r in generic.itertuples(index=False):
        key = (int(r.fold), int(r.target_fa_per_24h))
        if key in look_generic:
            raise ValueError("Duplicate generic cutoff")
        c = float(r.cutoff_exact)
        if not np.isfinite(c) or not 0 <= c <= 1:
            raise ValueError(f"Invalid generic cutoff {key}")
        look_generic[key] = c
    if set(look_generic) != {(f, t) for f in range(5) for t in TARGETS}:
        raise ValueError("Wrong fold/target combinations")
    return look_pk, look_generic


def preflight(repo: Path, inputs: dict[str, Path], *, pinned: bool = False):
    for name, p in inputs.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing {name}: {p}")
    for key, expected in EXPECTED_SHA256.items():
        actual = file_sha(inputs[key])
        if actual != expected:
            raise ValueError(f"STOP: {key} SHA-256 mismatch: {actual}")
        print(f"PASS {key}: SHA-256 {actual}", flush=True)
    p = require_primary(pd.read_csv(inputs["periods"]))
    patients = set(p.patient_id.astype(str))
    pk = pd.read_csv(inputs["pk"])
    gen = pd.read_csv(inputs["generic"])
    validate_cutoffs(pk, gen, patients)
    print("PASS: 43 primary patients, 645 P_k cutoffs, 15 generic cutoffs", flush=True)
    folds = pd.read_csv(inputs["folds"])
    subset = folds[folds.patient_id.isin(patients)]
    if len(subset) != 43 or subset.patient_id.nunique() != 43 or not set(subset.fold).issubset(set(range(5))):
        raise ValueError("STOP: invalid primary patient to fold mapping")
    if "primary_eligible_k3_6h" in subset and not subset.primary_eligible_k3_6h.astype(str).str.lower().isin(("true", "1", "yes")).all():
        raise ValueError("STOP: folds.csv disagrees with primary eligibility")
    print("PASS: primary fold mapping", flush=True)
    if pinned:
        if git(repo, "status", "--porcelain"):
            raise ValueError("STOP: dirty working tree")
        for key in ("scorer", "postproc", "pk", "generic", "runner"):
            pth = inputs[key]
            try: relative = pth.relative_to(repo)
            except ValueError: raise ValueError(f"STOP: {key} must be inside pinned repository")
            git(repo, "ls-files", "--error-unmatch", "--", str(relative))
            sha = git(repo, "rev-parse", f"HEAD:{relative}")
            actual_blob = git(repo, "hash-object", str(pth))
            if sha != actual_blob:
                raise ValueError(f"STOP: working {key} differs from pinned HEAD")
        print("PASS: scorer, postprocessor and cutoff files are committed at HEAD", flush=True)
        print("PINNED_COMMIT", git(repo, "rev-parse", "HEAD"), flush=True)
    return p


def score_union_intervals(valid_starts: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, float]:
    """Union of [start, start+2) valid scored windows, clipped to test interval.

    Provisional *secondary* QC definition, requires team confirmation.
    Returns nonoverlapping intervals and total seconds. No 1 Hz double-counting.
    """
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError("Invalid run test bounds")
    starts = np.asarray(valid_starts, dtype=float)
    if len(starts) and ((np.diff(starts) <= 0).any() or not np.isfinite(starts).all()):
        raise ValueError("Bad scored-window starts")
    a = np.maximum(starts, lo)
    b = np.minimum(starts + 2.0, hi)
    keep = b > a
    a, b = a[keep], b[keep]
    if not len(a):
        return np.empty((0, 2)), 0.0
    # b is monotone because starts are strictly increasing and width is fixed.
    begins = np.r_[0, np.flatnonzero(a[1:] > b[:-1] + 1e-8) + 1]
    ends = np.r_[begins[1:] - 1, len(b) - 1]
    intervals = np.column_stack((a[begins], b[ends]))
    return intervals, float(np.sum(intervals[:, 1] - intervals[:, 0]))


def overlap_with_intervals(onset: float, offset: float, union: np.ndarray) -> bool:
    if offset <= onset: raise ValueError("Invalid seizure")
    return any((a < offset and b > onset) for a, b in union)


def build_patient_metadata(pid: str, prow: pd.Series, recordings: pd.DataFrame,
                           seizures: pd.DataFrame) -> tuple[dict, float, dict, dict]:
    """Compute exact test run segments and per-run seizure objects.

    Return (bounds_by_run, primary_hours, seizures_by_run, recording_run_cumulative).
    """
    from event_scorer import Seizure
    r = recordings[recordings.patient_id == pid].sort_values("run").copy()
    if not len(r) or r.run.duplicated().any() or (r.duration_s <= 0).any():
        raise ValueError(f"Invalid recordings for {pid}")
    r["cum_start"] = r.duration_s.cumsum() - r.duration_s
    t0, t1 = float(prow.test_start_h) * 3600, float(prow.test_end_h) * 3600
    if t1 > float(r.duration_s.sum()) + 0.1:
        raise ValueError(f"Test ends beyond recorded EEG for {pid}")
    bounds = {}
    cum_by_run = {}
    for row in r.itertuples(index=False):
        run = int(row.run)
        cum = float(row.cum_start)
        dur = float(row.duration_s)
        cum_by_run[run] = cum
        lo, hi = max(0.0, t0 - cum), min(dur, t1 - cum)
        if hi > lo + 1e-7:
            bounds[run] = (lo, hi)
    if not bounds or min(bounds) != int(prow.test_first_run) or max(bounds) != int(prow.test_last_run):
        raise ValueError(f"Test run bounds mismatch for {pid}")
    observed_offset = bounds[min(bounds)][0]
    if abs(observed_offset - float(prow.test_first_run_offset_s)) > 0.1:
        raise ValueError(f"First-run offset mismatch for {pid}")
    seconds = sum(hi-lo for lo,hi in bounds.values())
    if abs(seconds - (t1-t0)) > 0.1:
        raise ValueError(f"Recorded test duration mismatch for {pid}: {seconds}, {t1-t0}")
    sz_by_run = {str(run): [] for run in bounds}
    p_seizures = seizures[seizures.patient_id == pid]
    for row in p_seizures.itertuples(index=False):
        run = int(row.run)
        if run not in bounds: continue
        onset, offset = float(row.onset_s), float(row.onset_s + row.duration_s)
        lo, hi = bounds[run]
        if onset >= hi or offset <= lo: continue
        if offset > hi + 1e-6:
            raise ValueError(f"Seizure straddles test END: unresolved protocol for {pid} run {run}")
        straddle = onset < lo
        sz_by_run[str(run)].append(Seizure(onset, offset, straddles_start=straddle))
    included_count = sum(not s.straddles_start for ses in sz_by_run.values() for s in ses)
    if included_count != int(prow.n_test_seizures):
        raise ValueError(f"Seizure denominator mismatch for {pid}: {included_count} vs {prow.n_test_seizures}")
    return bounds, seconds/3600, sz_by_run, cum_by_run


def choose_cutoff(pid: str, fold: int, target: int, variant: str, pk: dict, generic: dict):
    if variant == "generic":
        return "generic", generic[(fold, target)], "generic_trainfold"
    if variant == "threshold_only":
        return "generic", pk[(pid, "generic", target)][0], "P_k_generic_threshold_only"
    if variant not in PK_COLUMNS:
        raise ValueError(f"Unknown variant: {variant}")
    c, src = pk[(pid, variant, target)]
    return variant, c, src


def calculate_patient(pid: str, prow: pd.Series, fold: int, score_rows: pd.DataFrame,
                      recordings: pd.DataFrame, seizures: pd.DataFrame, pk: dict, generic: dict):
    from event_scorer import RunWindows, Seizure, score_runs
    bounds, test_hours, base_seizures, _ = build_patient_metadata(pid, prow, recordings, seizures)
    rows = score_rows.copy()
    parsed_runs = pd.to_numeric(rows["run"], errors="raise")
    if parsed_runs.isna().any() or (parsed_runs != np.floor(parsed_runs)).any():
        raise ValueError(f"Invalid run indices for {pid}")
    rows["run"] = parsed_runs.astype(int)
    if not len(rows) or rows.duplicated(subset=["run", "start_s"]).any():
        raise ValueError(f"Missing or duplicate patient-score windows: {pid}")
    if not set(rows.run).issubset(set(bounds)):
        raise ValueError(f"Out-of-test scored run for {pid}")
    for run, group in rows.groupby("run"):
        lo, hi = bounds[run]
        if ((group.start_s < lo - .01) | (group.start_s+2.0 > hi + .01)).any():
            raise ValueError(f"Out-of-test scored window for {pid}, run {run}")
    for col in PK_COLUMNS:
        if not np.isfinite(rows[col].astype(float)).all():
            raise ValueError(f"Non-finite score values for {pid}: {col}. QC policy unresolved")
    windows_by_variant = {variant: {} for variant in PK_COLUMNS}
    union_by_run = {}
    usable_seconds = 0.0
    for run, group in rows.groupby("run"):
        gg = group.sort_values("start_s")
        starts = gg.start_s.to_numpy(dtype=float)
        ints, seconds = score_union_intervals(starts, *bounds[run])
        union_by_run[str(run)] = ints
        usable_seconds += seconds
        for variant in PK_COLUMNS:
            windows_by_variant[variant][str(run)] = RunWindows(starts, gg[variant].to_numpy(dtype=float))
    usable_h = usable_seconds/3600
    if not (usable_h > 0 and usable_h <= test_hours + .0001):
        raise ValueError(f"Invalid usable hours for {pid}")
    tagged_seizures = {}
    for run, szs in base_seizures.items():
        union = union_by_run.get(run, np.empty((0,2)))
        tagged_seizures[run] = [Seizure(s.onset, s.offset,
                                       straddles_start=s.straddles_start,
                                       fully_dropped=(not overlap_with_intervals(max(s.onset, bounds[int(run)][0]), s.offset, union)
                                                      if not s.straddles_start else False))
                                   for s in szs]
    result = []
    for target in TARGETS:
        for variant in VARIANT_COLUMNS:
            col, cutoff, source = choose_cutoff(pid, fold, target, variant, pk, generic)
            stats = score_runs(windows_by_variant[col], tagged_seizures, cutoff,
                               test_hours=test_hours, usable_test_hours=usable_h)
            result.append(dict(patient_id=pid, fold=fold, variant=variant,
                               target_fa_per_24h=target, cutoff_source=source, **stats))
    return result


def score_protected(repo: Path, inputs: dict, primary: pd.DataFrame, output: Path):
    # Imported only in the explicit scoring path. This must be frozen, reviewed, and run once.
    if output.exists() or output.with_suffix(output.suffix + ".tmp").exists():
        raise FileExistsError("Refusing to overwrite existing scoring outputs")
    sys.path.insert(0, str((repo / 'src').resolve()))
    from event_scorer import score_runs  # noqa: F401
    pk, generic = validate_cutoffs(pd.read_csv(inputs['pk']), pd.read_csv(inputs['generic']),
                                   set(primary.patient_id.astype(str)))
    folds = pd.read_csv(inputs['folds']).set_index('patient_id')
    rec = pd.read_csv(inputs['recordings'])
    sz = pd.read_csv(inputs['seizures'])
    required = {'patient_id','run','duration_s'}
    if not required.issubset(rec.columns) or not {'patient_id','run','onset_s','duration_s','eventType'}.issubset(sz.columns):
        raise ValueError('Recording / seizure schema mismatch')
    sz = sz[sz.eventType.astype(str).str.startswith('sz')]
    scores = pd.read_csv(inputs['scores'], compression='gzip', dtype={'patient_id': str}, low_memory=False)
    if list(scores.columns) != SCORES_HEADER:
        raise ValueError('Official test score header mismatch')
    if set(scores.patient_id) != set(primary.patient_id):
        raise ValueError('Score patient set does not match 43 primary patients')
    if scores['run'].isna().any() or scores['start_s'].isna().any():
        raise ValueError('Missing test score times')
    if (scores['start_s'] < 0).any():
        raise ValueError('Negative window start')
    rows = []
    by_patient = {pid: g for pid,g in scores.groupby('patient_id',sort=False)}
    for prow in primary.itertuples(index=False):
        pid = str(prow.patient_id)
        block = calculate_patient(pid, pd.Series(prow._asdict()), int(folds.loc[pid,'fold']),
                                  by_patient[pid], rec, sz, pk, generic)
        rows += block
        print(f'PATIENT_DONE {pid} rows={len(block)}', flush=True)
    if len(rows) != PATIENTS * len(VARIANT_COLUMNS) * len(TARGETS):
        raise ValueError('Expected exactly 774 patient-variant-target rows')
    df = pd.DataFrame(rows).sort_values(['patient_id','variant','target_fa_per_24h'])
    if not set(RESULT_FIELDS).issubset(df.columns):
        raise ValueError('Missing output schema')
    temp = output.with_suffix(output.suffix + '.tmp')
    df[RESULT_FIELDS].to_csv(temp, index=False, lineterminator='\n', float_format='%.17g')
    temp.replace(output)
    print(f'OUTPUT {output}', flush=True)
    print(f'OUTPUT_SHA256 {file_sha(output)}', flush=True)
    print('STOP: Sindhya must verify output SHA before numbers are used.', flush=True)


def synthetic_tests(repo: Path):
    # No official T_k inputs or patient identifiers are read.
    a, seconds = score_union_intervals(np.array([0., 1., 5.]), 0., 10.)
    assert np.array_equal(a, np.array([[0., 3.], [5., 7.]]))
    assert seconds == 5.0
    assert overlap_with_intervals(1., 2., a)
    assert not overlap_with_intervals(3.1, 4.9, a)
    print('PASS synthetic overlapping-window union and dropped window checks')
    try:
        score_union_intervals(np.array([1.,1.]),0.,10.)
    except ValueError: pass
    else: raise AssertionError('Duplicate starts were accepted')
    print('PASS duplicate-window rejection')
    pk = {('sub-777','generic',1):(0.25, 'pk'),
          ('sub-777','personalized',1):(0.35,'personalized-pk')}
    generic = {(4,1):0.75}
    assert choose_cutoff('sub-777',4,1,'generic',pk,generic)[1] == .75
    assert choose_cutoff('sub-777',4,1,'threshold_only',pk,generic)[:2] == ('generic',.25)
    assert choose_cutoff('sub-777',4,1,'personalized',pk,generic)[:2] == ('personalized',.35)
    print('PASS synthetic generic vs threshold-only vs personalized cutoff mapping')
    sys.path.insert(0, str((repo / 'src').resolve()))
    import event_scorer  # requires the user's unchanged repository A6 implementation
    rec = pd.DataFrame([
        dict(patient_id='sub-777',run=1,duration_s=80.0,montage='left'),
        dict(patient_id='sub-777',run=2,duration_s=80.0,montage='left')])
    seizures = pd.DataFrame([
        dict(patient_id='sub-777',run=1,onset_s=0.0,duration_s=15.0,eventType='sz_foc'),
        dict(patient_id='sub-777',run=1,onset_s=25.0,duration_s=25.0,eventType='sz_foc'),
        dict(patient_id='sub-777',run=2,onset_s=25.0,duration_s=25.0,eventType='sz_foc')])
    periods = pd.Series(dict(test_first_run=1,test_last_run=2,
                             test_first_run_offset_s=10.0,test_start_h=10/3600,
                             test_end_h=160/3600,n_test_seizures=2))
    bounds, h, tagged, _ = build_patient_metadata('sub-777', periods, rec, seizures)
    assert len(tagged['1']) == 2 and tagged['1'][0].straddles_start
    assert abs(h - 150/3600) < 1e-10
    entries = []
    for run, starts in [(1,np.arange(10,79,dtype=float)),(2,np.arange(0,79,dtype=float))]:
        for start in starts:
            val = .95 if 24 <= start <= 50 else .01
            entries.append(dict(run=run,start_s=start,**{c:val for c in PK_COLUMNS}))
    pk2 = {(pid,c,t):(.5,'pk') for pid in ('sub-777',) for c in PK_COLUMNS for t in TARGETS}
    gen2 = {(f,t):.5 for f in range(5) for t in TARGETS}
    scored = calculate_patient('sub-777',periods,4,pd.DataFrame(entries),rec,seizures,pk2,gen2)
    assert len(scored) == 18
    assert {int(x['n_seizures']) for x in scored} == {2}
    assert {int(x['n_detected']) for x in scored} == {2}
    assert all(abs(x['test_hours']-150/3600) < 1e-10 for x in scored)
    assert all(x['cutoff_source'] == 'P_k_generic_threshold_only' for x in scored if x['variant']=='threshold_only')
    print('PASS synthetic two-run A6 scoring, D11 straddle exclusion, 18 event rows')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('synthetic-test','preflight','score-protected'))
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--scores', type=Path, default=Path.home()/'Downloads/scores_primary_k3_g6.csv.gz')
    p.add_argument('--pk', type=Path, default=Path.cwd()/'approved_cutoffs/pk_all_645_cutoffs_CANDIDATE_REVIEW_ONLY.csv')
    p.add_argument('--generic', type=Path, default=Path.cwd()/'approved_cutoffs/A7_FiveFold_Cutoffs_CONSOLIDATED_REVIEW_ONLY.csv')
    p.add_argument('--output', type=Path, default=Path.cwd()/'events.csv')
    p.add_argument('--confirm-one-time-protected-scoring', action='store_true')
    p.add_argument('--confirm-team-qc-interval-union', action='store_true')
    args = p.parse_args()
    if args.mode == 'synthetic-test':
        synthetic_tests(args.repo.resolve())
        return
    repo = args.repo.resolve()
    x = paths(repo, args)
    primary = preflight(repo, x, pinned=(args.mode == 'score-protected'))
    if args.mode == 'preflight':
        print('PREFLIGHT PASS (metadata and hashes only). Protected event scoring not performed.')
        print('UNRESOLVED: QC-valid interval-union policy and A6 integration require team acceptance.')
        return
    if not args.confirm_one_time_protected_scoring or not args.confirm_team_qc_interval_union:
        raise SystemExit('STOP: One-time scoring and secondary QC policy must be explicitly confirmed.')
    score_protected(repo, x, primary, args.output.resolve())


if __name__ == '__main__':
    main()
