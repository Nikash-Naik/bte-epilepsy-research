"""End-to-end synthetic checks of external sort, interrupt/resume and A6 parity."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))

from event_scorer import RunWindows, smooth_run
from threshold_calibration import calibrate_thresholds
from a7_checkpointed_diskbacked_deferred_review import (
    VerifiedCache, sha256, open_full_cache, check_source_hashes,
    build_candidates, open_candidates, advance_search, STATE, FINAL_CSV, FINAL_MANIFEST,
    CANDIDATES, INDEX, _save_state,
)


def synthetic(seed, directory):
    rng=np.random.default_rng(seed)
    raw={}; chunks_st=[]; chunks_sc=[]; off=[0]
    for run in range(4):
        n=int(rng.integers(30,70))
        ts=np.arange(n,dtype=np.float64)+rng.uniform(0,1)
        for j in range(1,n):
            if rng.random()<0.07:
                ts[j:]+=rng.uniform(2,450)
        values=rng.uniform(.0,.20,n)
        for _ in range(6):
            i=int(rng.integers(0,n)); j=min(n,i+int(rng.integers(1,9)))
            values[i:j]=rng.choice([0.65,0.75,0.83,0.91,0.98])
        raw[f'r{run}']=RunWindows(ts,values)
        st,sc=smooth_run(raw[f'r{run}'])
        chunks_st.append(st);chunks_sc.append(sc);off.append(off[-1]+len(st))
    st=np.concatenate(chunks_st).astype('<f8')
    sc=np.concatenate(chunks_sc).astype('<f8')
    directory.mkdir()
    st.tofile(directory/'starts.bin');sc.tofile(directory/'scores.bin')
    start_mm=np.memmap(directory/'starts.bin',dtype='<f8',shape=st.shape,mode='r')
    score_mm=np.memmap(directory/'scores.bin',dtype='<f8',shape=sc.shape,mode='r')
    m={'fold':0, 'outputs_sha256':{'d9_smoothed_generic_f64.bin':sha256(directory/'scores.bin')}}
    c=VerifiedCache(start_mm,score_mm,np.asarray(off,dtype=np.int64),m,
                    'synthetic_manifest_sha_'+str(seed),frozenset())
    return c,raw,sc


@pytest.mark.parametrize('seed',range(8))
def test_external_sort_checkpoint_resume_matches_frozen_exhaustive(seed,tmp_path):
    cache,raw,scores=synthetic(seed,tmp_path/'data')
    dest=tmp_path/'candidate_work'
    index=build_candidates(cache,dest,chunk_rows=53,min_free_bytes=0)
    candidates,info=open_candidates(cache,dest)
    expected=np.unique(np.r_[0.0,np.nextafter(np.unique(scores),np.inf)])
    expected=expected[expected<=1.0]
    np.testing.assert_array_equal(candidates,expected)
    assert index['candidate_count']==len(expected)
    hours=(12.,24.,48.,96.)[seed%4]
    baseline=calibrate_thresholds(raw,calibration_hours=hours,
                                  cutoff_source='synthetic',engine='numba')
    state=advance_search(cache,candidates,info,dest,calibration_hours=hours,max_steps=1)
    assert not (dest/FINAL_CSV).exists()
    assert state['status']=='INCOMPLETE_NOT_CALIBRATED'
    for _ in range(1000):
        if state['all_targets_final']:
            break
        state=advance_search(cache,candidates,info,dest,calibration_hours=hours,
                             max_steps=3,resume=True)
    assert state['all_targets_final'], 'synthetic search did not finish'
    assert (dest/FINAL_CSV).exists()
    assert (dest/FINAL_MANIFEST).exists()
    import csv
    with (dest/FINAL_CSV).open() as f:
        actual=list(csv.DictReader(f))
    assert [int(row['target_fa_per_24h']) for row in actual]==[1,2,5]
    for e,a in zip(baseline,actual):
        assert float(a['cutoff'])==e.cutoff
        assert int(a['calibration_alarms'])==e.calibration_alarm_count
        assert int(a['candidate_rank'])==e.candidate_rank
    # Completed checkpoint resume is a no-op with output integrity checks.
    done=advance_search(cache,candidates,info,dest,calibration_hours=hours,
                        max_steps=1,resume=True)
    assert done['all_targets_final']


def test_refuse_incomplete_candidate_and_source_identity(tmp_path):
    cache, raw, scores=synthetic(9,tmp_path/'d')
    w=tmp_path/'w'
    report=build_candidates(cache,w,chunk_rows=50,min_free_bytes=0)
    c,index=open_candidates(cache,w)
    (w/'INCOMPLETE_SORT_DO_NOT_USE.txt').write_text('incomplete')
    with pytest.raises(ValueError,match='Incomplete candidate'):
        open_candidates(cache,w)
    (w/'INCOMPLETE_SORT_DO_NOT_USE.txt').unlink()
    with (w/CANDIDATES).open('ab') as f:
        f.write(b'x')
    with pytest.raises(ValueError,match='length mismatch'):
        open_candidates(cache,w)


def test_checkpoint_sha_resume_tamper(tmp_path):
    cache,raw,_=synthetic(11,tmp_path/'d')
    w=tmp_path/'w'
    build_candidates(cache,w,chunk_rows=30,min_free_bytes=0)
    c,index=open_candidates(cache,w)
    advance_search(cache,c,index,w,calibration_hours=24,max_steps=1)
    p=w/STATE
    d=json.loads(p.read_text())
    d['status']='ALL_TARGETS_VERIFIED_REVIEW_ONLY'
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='integrity checksum'):
        advance_search(cache,c,index,w,calibration_hours=24,max_steps=1,resume=True)


def test_checkpoint_refuses_changed_hours_or_code_context(tmp_path):
    cache,raw,_=synthetic(12,tmp_path/'d')
    w=tmp_path/'w'
    build_candidates(cache,w,chunk_rows=30,min_free_bytes=0)
    c,index=open_candidates(cache,w)
    advance_search(cache,c,index,w,calibration_hours=24,max_steps=1)
    with pytest.raises(ValueError,match='Resume identity mismatch'):
        advance_search(cache,c,index,w,calibration_hours=25,max_steps=1,resume=True)


def test_budget_fail_does_not_release(tmp_path):
    cache,raw,_=synthetic(13,tmp_path/'d')
    w=tmp_path/'w'
    build_candidates(cache,w,chunk_rows=20,min_free_bytes=0)
    c,index=open_candidates(cache,w)
    advance_search(cache,c,index,w,calibration_hours=24,max_steps=1)
    with pytest.raises(RuntimeError,match='budget exhausted'):
        for _ in range(200):
            advance_search(cache,c,index,w,calibration_hours=24,max_steps=5,
                           max_bound_checks_per_target=1,resume=True)
    assert not (w/FINAL_CSV).exists()


def test_partial_manifest_rejected_before_loading_arrays(tmp_path):
    d=tmp_path/'partial';d.mkdir()
    (d/'manifest.json').write_text(json.dumps({
        'kind':'A7_GENERIC_STREAMED_BACKGROUND_REVIEW_ONLY',
        'status':'PARTIAL_SMOKE_ONLY_NOT_CALIBRATED',
        'fold':0,'training_patients_processed':10,
        'full_frozen_training_fold':False,
    }))
    with pytest.raises(ValueError,match='Not a complete'):
        open_full_cache(d)


def test_full_cache_verifies_100_patients_run_boundaries_and_hashes(tmp_path):
    d=tmp_path/'full';d.mkdir()
    n=300
    starts=np.tile(np.arange(3,dtype='<f8'),100)
    scores=np.linspace(0,.8,n,dtype='<f8')
    starts.tofile(d/'start_seconds_f64.bin')
    scores.tofile(d/'d9_smoothed_generic_f64.bin')
    with (d/'run_offsets.jsonl').open('w') as f:
        for i in range(100):
            f.write(json.dumps({'patient_id':f'sub-{i:03d}', 'run':'r1',
                       'start_index_inclusive':i*3,'stop_index_exclusive':i*3+3})+'\n')
    sources=[]
    for name in ('archive.zip','folds.csv','hours.csv','fold_audit.csv','audit_manifest.json'):
        path=d/name;path.write_text(name);sources.append(path)
    m={'kind':'A7_GENERIC_STREAMED_BACKGROUND_REVIEW_ONLY',
       'status':'PREPROCESSING_ONLY_FULL_FOLD_NOT_CALIBRATED',
       'full_frozen_training_fold':True,'no_thresholds_calculated':True,
       'protected_Tk_accessed':False,'calibration_hours':None,
       'training_patients_processed':100,'training_patients_expected':100,
       'background_rows_written':n,'expected_full_background_rows':n,
       'runs_written':100,'numerical_dtype':'float64',
       'run_offsets_encoding':'half-open','fold':0,
       'frozen_input_sha256':{p.name:sha256(p) for p in sources},
       'outputs_sha256':{p.name:sha256(p) for p in
          [d/'start_seconds_f64.bin',d/'d9_smoothed_generic_f64.bin',d/'run_offsets.jsonl']}}
    (d/'manifest.json').write_text(json.dumps(m))
    expected={f'sub-{i:03d}' for i in range(100)}
    cache=open_full_cache(d,expected_fold=0,expected_patients=expected)
    assert len(cache.scores)==n
    check_source_hashes(cache,sources)
    with pytest.raises(ValueError,match='patient'):
        open_full_cache(d,expected_patients={'not-there'})
    (d/'d9_smoothed_generic_f64.bin').write_bytes(b'x'+(d/'d9_smoothed_generic_f64.bin').read_bytes())
    with pytest.raises(ValueError,match='hash mismatch'):
        open_full_cache(d)


def test_team_hash_binding_controls_index_state_and_final_manifest(tmp_path):
    from a7_checkpointed_diskbacked_deferred_review import _load_state
    cache, raw, scores = synthetic(21, tmp_path/'data')
    bound = {
        'team_receipt_sha256': 'a'*64,
        'team_manifest_sha256': 'b'*64,
        'generic_archive_sha256': 'c'*64,
        'verified_generic_member_count': 125,
        'pk_file_sha256': None,
    }
    candidate_dir = tmp_path / 'candidate_dir'
    build_candidates(cache, candidate_dir, chunk_rows=50,
                     min_free_bytes=0, team_hash_binding=bound)
    c, idx = open_candidates(cache, candidate_dir, team_hash_binding=bound)
    with pytest.raises(ValueError, match='Team SHA-256 binding mismatch'):
        open_candidates(cache, candidate_dir,
                        team_hash_binding={**bound, 'team_receipt_sha256':'d'*64})
    state=advance_search(cache,c,idx,candidate_dir,calibration_hours=24,
                         team_hash_binding=bound,max_steps=2)
    assert state['identity']['team_hash_binding']==bound
    with pytest.raises(ValueError, match='Team SHA-256 binding mismatch'):
        advance_search(cache,c,idx,candidate_dir,calibration_hours=24,
                       team_hash_binding={**bound,'team_receipt_sha256':'d'*64},
                       max_steps=1,resume=True)
    for _ in range(1000):
        if state['all_targets_final']:
            break
        state=advance_search(cache,c,idx,candidate_dir,calibration_hours=24,
                             team_hash_binding=bound,max_steps=3,resume=True)
    assert state['all_targets_final']
    manifest=json.loads((candidate_dir/FINAL_MANIFEST).read_text())
    assert manifest['team_hash_binding']==bound
    assert _load_state(candidate_dir/STATE)['identity']['team_hash_binding']==bound
    final=advance_search(cache,c,idx,candidate_dir,calibration_hours=24,
                         team_hash_binding=bound,max_steps=1,resume=True)
    assert final['all_targets_final']


def test_team_receipt_invalid_or_changed_inputs_are_blocked(tmp_path):
    from a7_checkpointed_generic_fold_deferred_review import load_team_binding
    from a7_checkpointed_diskbacked_deferred_review import sha256
    d=tmp_path
    original=d/'generic_trainfold_scores.zip';original.write_bytes(b'archive-fake')
    manifest=d/'event_inputs_sha256.json';manifest.write_text('{"ver":"1"}')
    rec=d/'receipt.json'
    members={f'generic_trainfold_scores/sub-{i:03d}.parquet': 'a'*64 for i in range(1,126)}
    data={'schema':'A7_SINDHYA_EVENT_INPUT_HASH_BINDING_REVIEW_v1',
          'status':'ALL_125_GENERIC_ZIP_MEMBERS_SHA256_MATCH_TEAM_MANIFEST',
          'verified_generic_member_count':125,
          'generic_member_sha256':members,
          'protected_Tk_scored':False,
          'team_manifest_sha256':sha256(manifest),
          'archive_sha256':sha256(original)}
    rec.write_text(json.dumps(data))
    bound=load_team_binding(rec,manifest,original)
    assert bound['verified_generic_member_count']==125
    assert bound['team_receipt_sha256']==sha256(rec)
    manifest.write_text('{"ver":"2"}')
    with pytest.raises(ValueError,match='no longer matches'):
        load_team_binding(rec,manifest,original)
    manifest.write_text('{"ver":"1"}')
    data['generic_member_sha256'].pop('generic_trainfold_scores/sub-001.parquet')
    rec.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Invalid or incomplete'):
        load_team_binding(rec,manifest,original)


def test_independent_union_hours_from_run_boundaries(tmp_path):
    from a7_checkpointed_generic_fold_deferred_review import independent_union_seconds
    cache, _, _ = synthetic(23, tmp_path/'background')
    expected = 0.0
    for j in range(len(cache.offsets)-1):
        start, stop = map(int, cache.offsets[j:j+2])
        s = cache.starts[start:stop]
        windows = sorted((float(t),float(t)+2.) for t in s)
        end = -float('inf')
        for a,b in windows:
            expected += max(0.,b-max(a,end))
            end = max(end,b)
    assert independent_union_seconds(cache) == pytest.approx(expected, abs=1e-9)
