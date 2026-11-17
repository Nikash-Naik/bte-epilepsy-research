"""No real EEG; tests the manifest parser against synthetic shapes."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from a7_verify_team_event_hashes import collect_sha_entries,map_members


def test_nested_sha_dicts():
    expected={f'generic_trainfold_scores/sub-{i:03d}.parquet' for i in range(1,126)}
    doc={'generic_trainfold_scores':{f'sub-{i:03d}.parquet':f'{i:064x}' for i in range(1,126)}}
    result=map_members(collect_sha_entries(doc),expected)
    assert len(result)==125 and result['generic_trainfold_scores/sub-001.parquet']==f'{1:064x}'


def test_list_of_path_digest_objects():
    expected={'generic_trainfold_scores/sub-001.parquet'}
    doc={'files':[{'path':'generic_trainfold_scores/sub-001.parquet','sha256':'a'*64}]}
    result=map_members(collect_sha_entries(doc),expected)
    assert result['generic_trainfold_scores/sub-001.parquet']=='a'*64


def test_missing_hash_fails_closed():
    with pytest.raises(ValueError,match='matched only'):
        map_members(collect_sha_entries({'files':{'sub-001.parquet':'a'*64}}),
                    {'generic_trainfold_scores/sub-001.parquet','generic_trainfold_scores/sub-002.parquet'})


def test_conflicting_hashes_fail_closed():
    with pytest.raises(ValueError,match='Conflicting'):
        map_members(collect_sha_entries({'rows':[
            {'path':'generic_trainfold_scores/sub-001.parquet','sha256':'a'*64},
            {'path':'generic_trainfold_scores/sub-001.parquet','sha256':'b'*64}]}),
            {'generic_trainfold_scores/sub-001.parquet'})
