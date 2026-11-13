import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/export_pk_generic_scores.py'
spec=importlib.util.spec_from_file_location('export_pk_generic_scores',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_requires_explicit_calibration_only_ack(tmp_path):
    with pytest.raises(SystemExit,match='ack-calibration-only'):
        module.export(SimpleNamespace(ack_calibration_only=False))


def test_rejects_nonfrozen_reference(tmp_path):
    m=tmp_path/'meta.json';m.write_text(json.dumps({'prereg_tag':'pilot'}))
    with pytest.raises(ValueError,match='Frozen prereg-v1.1'):
        module.export(SimpleNamespace(ack_calibration_only=True,official_code=tmp_path/'fake.py',reference_meta=m))
