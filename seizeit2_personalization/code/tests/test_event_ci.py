"""Tests for event_ci.py on synthetic events (no EEG, no real scores).
Run from seizeit2_personalization/: python -m pytest code/tests/test_event_ci.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import event_ci as E  # noqa: E402


def fake_events(n=12, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        n_sz, hours = int(rng.integers(1, 6)), float(rng.uniform(5, 80))
        for t in E.TARGETS:
            for v in E.VARIANTS:
                det = int(rng.integers(0, n_sz + 1))
                rows.append(dict(patient_id=f"sub-{i:03d}", variant=v, target_fa_per_24h=t, n_seizures=n_sz,
                                 test_hours=hours, sensitivity=det / n_sz, fa_per_24h=float(rng.uniform(0, 2 * t))))
    return pd.DataFrame(rows)


def test_gain_and_ci_match_a_direct_computation():
    ev = fake_events()
    out = E.run(ev)
    t = ev[ev.target_fa_per_24h == 2].pivot(index="patient_id", columns="variant", values="sensitivity")
    g = (t.personalized - t.generic).to_numpy()
    rng = np.random.default_rng(0)
    means = g[rng.integers(0, len(g), size=(10_000, len(g)))].mean(axis=1)
    r = out["sensitivity"]["2"]["gains_vs_generic"]["personalized"]
    assert r["mean_gain"] == pytest.approx(g.mean())
    assert r["bootstrap_ci95_mean"] == pytest.approx([np.percentile(means, 2.5), np.percentile(means, 97.5)])
    assert r["n_patients"] == 12


def test_other_patient_is_the_mean_of_the_two_donor_seeds():
    ev = fake_events()
    out = E.run(ev)
    t = ev[ev.target_fa_per_24h == 5].pivot(index="patient_id", columns="variant", values="fa_per_24h")
    expected = ((t.other_patient_s0 + t.other_patient_s1) / 2).mean()
    assert out["fa_per_24h"]["5"]["levels"]["other_patient"]["mean"] == pytest.approx(expected)


def test_undefined_sensitivity_is_left_out_and_counted():
    ev = fake_events()
    ev.loc[(ev.patient_id == "sub-000") & (ev.variant == "threshold_only"), "sensitivity"] = np.nan
    r = E.run(ev)["sensitivity"]["1"]["gains_vs_generic"]["threshold_only"]
    assert r["n_patients"] == 11 and r["n_undefined"] == 1


@pytest.mark.parametrize("break_it, message", [
    (lambda ev: pd.concat([ev, ev.iloc[:1]]), "duplicate"),
    (lambda ev: ev.drop(index=5), "missing"),
    (lambda ev: ev.assign(test_hours=np.where(ev.variant == "personalized", ev.test_hours + 1, ev.test_hours)), "test_hours"),
    (lambda ev: ev.replace({"variant": {"background_only": "bg"}}), "unknown variants"),
])
def test_inconsistent_events_are_refused(break_it, message):
    with pytest.raises(SystemExit, match=message):
        E.run(break_it(fake_events()))
