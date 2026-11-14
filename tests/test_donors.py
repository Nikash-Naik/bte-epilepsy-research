"""The other-patient control takes the donor's first k seizures that have usable windows
(prereg.md section 13, 2026-11-09): a seizure QC removed entirely is skipped.

Run with: python -m pytest tests/test_donors.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import personalize_strong as PS  # noqa: E402


def study_with_donor(tmp_path, onsets, usable):
    """One donor, one 10 000 s run, one-minute seizures at `onsets`; windows only for `usable` ones."""
    runs = pd.DataFrame({"patient": "122", "run": [1], "start_s": [0.0], "end_s": [1e4], "duration_s": [1e4]})
    sz = pd.DataFrame({"patient": "122", "run": 1, "abs_onset_s": onsets, "abs_end_s": [o + 60 for o in onsets]})
    start, label, which = [], [], []
    for j, o in enumerate(onsets):
        if j in usable:
            s = np.arange(o, o + 59)
            start += list(s); label += [1] * len(s); which += [j] * len(s)
    bg = np.arange(0, 1e4 - 2, 500.0)
    bg = bg[~np.any([(bg < o + 60) & (bg + 2 > o) for o in onsets], axis=0)]
    start += list(bg); label += [0] * len(bg); which += [-1] * len(bg)
    emb = np.array(which, np.float16)[:, None].repeat(4, axis=1)  # each window's embedding = its seizure number
    np.savez(tmp_path / "sub-122.npz", emb=emb, run=np.ones(len(start), int), start_s=np.array(start, float), label=np.array(label))
    study = PS.Study.__new__(PS.Study)
    study.args, study.runs, study.sz = SimpleNamespace(emb_sub=tmp_path), runs, sz
    return study


def test_a_seizure_without_windows_is_skipped_so_the_donor_still_gives_k(tmp_path):
    study = study_with_donor(tmp_path, onsets=[1000, 3000, 5000, 7000, 9000], usable={0, 1, 3, 4})
    X, ids = study.donor_seizures("122", 3)
    assert sorted(set(X[:, 0].astype(int))) == [0, 1, 3]  # seizures 1, 2 and 4
    assert sorted(set(ids)) == [0, 1, 2] and np.bincount(ids).min() > 0  # numbered among the donated three


def test_with_all_seizures_usable_the_first_k_are_taken(tmp_path):
    study = study_with_donor(tmp_path, onsets=[1000, 3000, 5000, 7000], usable={0, 1, 2, 3})
    X, ids = study.donor_seizures("122", 3)
    assert sorted(set(X[:, 0].astype(int))) == [0, 1, 2] and sorted(set(ids)) == [0, 1, 2]


def test_too_few_usable_seizures_stops(tmp_path):
    study = study_with_donor(tmp_path, onsets=[1000, 3000, 5000], usable={0, 2})
    with pytest.raises(SystemExit, match="only 2 seizures with usable windows"):
        study.donor_seizures("122", 3)
