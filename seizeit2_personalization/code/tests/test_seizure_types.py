"""Tests for seizure_types.py on synthetic windows (no EEG, no real scores).
Run from seizeit2_personalization/: python -m pytest code/tests/test_seizure_types.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_primary as S  # noqa: E402
import seizure_types as T  # noqa: E402

RNG = np.random.default_rng(7)
CODES = ["sz_foc_ia_nm", "sz_foc_a_m_hyperkinetic"]


def synthetic(n_patients=6):
    """Each patient: one run of 2,000 s, one seizure of each of two types, scores mildly informative."""
    rows, sz = [], []
    for i in range(n_patients):
        pid = f"sub-{i:03d}"
        seizures = [(200.0, 40.0, CODES[0]), (1200.0, 60.0, CODES[1])]
        for on, du, code in seizures:
            sz.append(dict(patient_id=pid, run=1, onset_s=on, duration_s=du, eventType=code))
        for st in np.arange(0, 2000, 2.0):
            lab = int(any(on <= st and st + 2 <= on + du for on, du, _ in seizures))
            g = RNG.normal(lab * 1.0, 1)
            rows.append(dict(patient_id=pid, run=1, start_s=st, label=lab, generic=g,
                             personalized=g + lab * RNG.normal(0.5, 0.2), background_only=g + RNG.normal(0, 0.1)))
    return pd.DataFrame(rows), pd.DataFrame(sz)


def test_groups_follow_the_ilae_onset_and_awareness_class():
    assert T.seizure_group("sz_foc_ia_m_automatisms") == "focal impaired awareness"
    assert T.seizure_group("sz_foc_a_nm") == "focal aware"
    assert T.seizure_group("sz_foc_ua_m") == "focal unknown awareness"
    assert T.seizure_group("sz_foc_f2b") == "focal to bilateral tonic-clonic"
    assert T.seizure_group("sz_uo_m_myoclonic") == "unknown onset"
    with pytest.raises(SystemExit):
        T.seizure_group("bckg")


def test_a_window_in_two_overlapping_seizures_takes_the_earlier_ones_type():
    df = pd.DataFrame(dict(patient_id="sub-000", run=1, start_s=[100.0, 110.0, 130.0], label=[1, 1, 1]))
    sz = pd.DataFrame(dict(patient_id="sub-000", run=1, onset_s=[100.0, 108.0], duration_s=[20.0, 40.0],
                           eventType=["sz_foc_a_nm", "sz_foc_ia_nm"]))
    types = T.assign_types(df, sz, "group")
    assert list(types) == ["focal aware", "focal aware", "focal impaired awareness"]


def test_a_seizure_window_outside_every_annotation_is_refused():
    df = pd.DataFrame(dict(patient_id="sub-000", run=1, start_s=[500.0], label=[1]))
    sz = pd.DataFrame(dict(patient_id="sub-000", run=1, onset_s=[100.0], duration_s=[20.0], eventType=["sz_foc_a_nm"]))
    with pytest.raises(SystemExit, match="no annotated seizure"):
        T.assign_types(df, sz, "group")


def test_per_type_gain_uses_that_types_seizures_against_all_background():
    df, sz = synthetic()
    res, pp = T.run(df, sz, "generic", ["personalized", "background_only"], {}, "group")
    assert set(res) == {"focal aware", "focal impaired awareness"}
    for pid, g in df.groupby("patient_id"):
        keep = (g.label == 0) | ((g.start_s >= 200) & (g.start_s + 2 <= 240))
        y, h = g.label[keep].to_numpy(), g[keep]
        direct = S.auroc(y, h.personalized.to_numpy()) - S.auroc(y, h.generic.to_numpy())
        row = pp[(pp.seizure_type == "focal impaired awareness")].loc[pid]
        assert row.auroc_gain_personalized == pytest.approx(direct)
    s = res["focal impaired awareness"]["auroc"]["personalized"]
    gains = pp[pp.seizure_type == "focal impaired awareness"].auroc_gain_personalized
    assert s["n_patients"] == 6 and s["mean_gain"] == pytest.approx(gains.mean())
    assert s["bootstrap_ci95_mean"] == pytest.approx(S.bootstrap_ci(gains.to_numpy()))


def test_a_patient_without_a_type_is_left_out_of_that_type_only():
    df, sz = synthetic()
    aware = (sz.patient_id == "sub-000") & (sz.eventType == CODES[1])
    on, du = sz.loc[aware, ["onset_s", "duration_s"]].iloc[0]
    df.loc[(df.patient_id == "sub-000") & (df.start_s >= on) & (df.start_s + 2 <= on + du), "label"] = 0
    sz = sz[~aware]
    res, pp = T.run(df, sz, "generic", ["personalized"], {}, "group")
    assert res["focal aware"]["n_patients"] == 5
    assert res["focal impaired awareness"]["n_patients"] == 6
    assert "sub-000" not in pp[pp.seizure_type == "focal aware"].index


def test_types_with_too_few_patients_are_counted_but_not_summarized():
    df, sz = synthetic(n_patients=4)
    res, _ = T.run(df, sz, "generic", ["personalized"], {}, "group", min_patients=5)
    assert res["focal aware"]["n_patients"] == 4 and "auroc" not in res["focal aware"]
