#!/usr/bin/env python3
"""Independent A6 recount + hash/status audit on one TRAINING-only fold.

Does not prove global minimality by itself; Sindhya still reviews certificates.
Never accepts a protected test/T_k input path.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from a7_checkpointed_diskbacked_deferred_review import (sha256,_state_seal,open_full_cache,open_candidates)
from event_scorer import alarms_from_smoothed


def audit(fold: int, work: Path, cache_dir: Path):
    assert fold in (2,3,4)
    stpath=work/'search_state_NOT_FINAL.json'
    st=json.loads(stpath.read_text())
    if (st.get('status')!='ALL_TARGETS_VERIFIED_REVIEW_ONLY' or
        st.get('all_targets_final') is not True or
        st.get('checkpoint_sha256')!=_state_seal(st) or
        st.get('identity',{}).get('fold')!=fold or
        st['identity'].get('search_strategy')!='DEFERRED_EXACT_split_if_width_gt_32_v1'):
        raise ValueError('STOP: final search state or seal invalid')
    cache=open_full_cache(cache_dir,expected_fold=fold)
    candidates,index=open_candidates(cache,work,team_hash_binding=st['identity']['team_hash_binding'])
    if (st['identity']['candidate_sha256']!=index['candidate_sha256'] or
        st['identity']['cache_manifest_sha256']!=cache.manifest_sha256):
        raise ValueError('STOP: candidate/cache identity mismatch')
    mpath=work/'generic_calibration_CANDIDATE_REVIEW_ONLY_manifest.json'
    csvpath=work/'generic_cutoffs_CANDIDATE_REVIEW_ONLY.csv'
    m=json.loads(mpath.read_text())
    if (m.get('fold')!=fold or m.get('status')!='REVIEW_ONLY_NOT_APPROVED'
        or m.get('training_only') is not True or m.get('protected_Tk_accessed') is not False
        or m.get('results_csv_sha256')!=sha256(csvpath)
        or m.get('search_state_sha256')!=sha256(stpath)
        or m.get('candidate_sha256')!=index['candidate_sha256']
        or m.get('team_hash_binding')!=st['identity']['team_hash_binding']):
        raise ValueError('STOP: cutoff manifest invalid or hash mismatch')
    rows=list(csv.DictReader(csvpath.open()))
    if len(rows)!=3 or {int(x['target_fa_per_24h']) for x in rows}!={1,2,5}:
        raise ValueError('STOP: final cutoff file is not exactly three targets')
    hours=float(m['audited_calibration_hours'])
    for row in rows:
        target=int(row['target_fa_per_24h']);t=st['target_states'][str(target)]
        cutoff=float(row['cutoff']);rank=int(row['candidate_rank'])
        if (t['status']!='VERIFIED_INTERNAL_NOT_RELEASED'
            or not 0<=rank<len(candidates)
            or float(candidates[rank]).hex()!=cutoff.hex()
            or float(t['selected_cutoff']).hex()!=cutoff.hex()
            or int(t['selected_rank'])!=rank
            or int(t['selected_alarms'])!=int(row['calibration_alarms'])):
            raise ValueError(f'STOP: target {target} selected rank/cutoff/state inconsistent')
        cap=math.floor(target*hours/24)
        alarms=0
        for i in range(len(cache.offsets)-1):
            a,b=int(cache.offsets[i]),int(cache.offsets[i+1])
            alarms+=len(alarms_from_smoothed(np.asarray(cache.starts[a:b]),
                                             np.asarray(cache.scores[a:b]),cutoff))
        if alarms!=int(row['calibration_alarms']) or alarms>cap:
            raise ValueError(f'STOP: independent A6 recount differs for target {target}: {alarms}')
        print(f'PASS Fold {fold} target {target}: independent A6 alarms={alarms}, cap={cap}, cutoff={cutoff:.17g}, rank={rank}')
    print('PASS TRAINING-ONLY internal checkpoint/manifests and independent A6 recounts.')
    print('NOT final scientific signoff: send minimality certificates and hashes to Sindhya; NO T_k scored.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fold',type=int,required=True,choices=(2,3,4))
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--cache',type=Path,required=True)
    args=ap.parse_args();audit(args.fold,args.work,args.cache)
if __name__=='__main__':main()
