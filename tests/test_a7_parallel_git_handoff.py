"""Focused source/config isolation tests for the Git handoff runner."""
import importlib.util
import json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('a7_team_runner', ROOT/'scripts/a7_deferred_parallel_trainonly.py')
mod=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(mod)

def test_pinned_scientific_sources_fail_closed_if_changed(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();(repo/'src').mkdir(); (repo/'docs').mkdir()
    (repo/'src/engine.py').write_text('a')
    import hashlib
    good=hashlib.sha256(b'a').hexdigest()
    pins=repo/'docs/pins.json'
    pins.write_text(json.dumps({'schema':'A7_DEFERRED_SOURCE_PINS_v1','scientific_source_sha256':{'src/engine.py':good}}))
    mod.check_scientific_sources(repo,pins)
    (repo/'src/engine.py').write_text('b')
    with pytest.raises(ValueError,match='source mismatch'):
        mod.check_scientific_sources(repo,pins)

def test_config_rejects_data_output_inside_repository(tmp_path):
    repo=tmp_path/'repo';repo.mkdir()
    paths={k:str(tmp_path/k) for k in mod.FIELDS}
    for k in mod.FIELDS:
        (tmp_path/k).touch() if k!='out_root' else (tmp_path/k).mkdir()
    paths['out_root']=str(repo/'results')
    config=tmp_path/'cfg.json';config.write_text(json.dumps(paths))
    with pytest.raises(ValueError,match='outside the git repository'):
        mod.config_paths(config,repo)

def test_config_rejects_extra_tk_key(tmp_path):
    repo=tmp_path/'repo';repo.mkdir()
    paths={k:str(tmp_path/k) for k in mod.FIELDS};paths['protected_test']='/private/tk.csv'
    cfg=tmp_path/'cfg.json';cfg.write_text(json.dumps(paths))
    with pytest.raises(ValueError,match='no T_k fields'):
        mod.config_paths(cfg,repo)

def test_fold_path_isolation(tmp_path):
    paths={'out_root':tmp_path}
    for fold in (2,3,4):
        cache,work=mod.fold_paths(paths,fold)
        assert cache!=work
        assert f'fold{fold}' in cache.name and f'fold{fold}' in work.name
    with pytest.raises(ValueError):mod.fold_paths(paths,1)
