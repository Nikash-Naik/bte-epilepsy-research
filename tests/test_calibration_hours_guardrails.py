import importlib.util
from pathlib import Path
import pandas as pd
import pytest
path=Path(__file__).resolve().parents[1]/'scripts/calibrate_pk_generic.py'
spec=importlib.util.spec_from_file_location('calibrate_pk_generic',path)
x=importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)


def test_rejects_missing_mask_provenance():
    f=pd.DataFrame([{'patient_id':'a','calibration_hours':12,
                     'hours_source':'P_k audit', 'audited_mask_sha256':''}])
    with pytest.raises(ValueError,match='mask provenance'):
        x.validate_hours(f,['a'])


def test_rejects_missing_patients():
    f=pd.DataFrame([{'patient_id':'a','calibration_hours':12,
                     'hours_source':'P_k audit', 'audited_mask_sha256':'f'*64}])
    with pytest.raises(ValueError,match='patient IDs'):
        x.validate_hours(f,['a','b'])


def test_accepts_complete_audited_input():
    f=pd.DataFrame([{'patient_id':'a','calibration_hours':12,
                     'hours_source':'P_k audit', 'audited_mask_sha256':'f'*64}])
    assert float(x.validate_hours(f,['a']).loc['a','calibration_hours'])==12
