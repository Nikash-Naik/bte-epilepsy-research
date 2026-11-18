"""Synthetic tests for event_ci.py; no EEG or protected primary outcomes required."""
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
                false = int(rng.integers(0, 25))
                rows.append(dict(patient_id=f"sub-{i:03d}", variant=v, target_fa_per_24h=t,
                                 n_seizures=n_sz, n_detected=det, test_hours=hours,
                                 n_false_alarms=false, sensitivity=det / n_sz,
                                 fa_per_24h=24.0 * false / hours))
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


@pytest.mark.parametrize("break_it, message", [
    (lambda ev: pd.concat([ev, ev.iloc[:1]]), "duplicate"),
    (lambda ev: ev.drop(index=5), "missing"),
    (lambda ev: ev.assign(test_hours=np.where(ev.variant == "personalized", ev.test_hours + 1, ev.test_hours)), "fa_per_24h does not match"),
    (lambda ev: ev.replace({"variant": {"background_only": "bg"}}), "unknown variants"),
    (lambda ev: ev.assign(fa_per_24h=np.where(ev.variant == "generic", -1., ev.fa_per_24h)), "fa_per_24h cannot be negative"),
    (lambda ev: ev.assign(test_hours=np.where(ev.variant == "generic", np.nan, ev.test_hours)), "test_hours contains non-finite"),
    (lambda ev: ev.assign(n_seizures=0), "n_seizures must be a positive"),
    (lambda ev: ev.assign(sensitivity=np.nan), "sensitivity contains non-finite"),
    (lambda ev: ev.assign(sensitivity=np.where(ev.variant == "generic", 0.2, ev.sensitivity)), "sensitivity does not match"),
    (lambda ev: ev.assign(n_detected=100), "n_detected must be an integer"),
    (lambda ev: ev.assign(n_false_alarms=-1), "n_false_alarms must be a nonnegative"),
    (lambda ev: ev.assign(fa_per_24h=np.where(ev.variant == "generic", 999, ev.fa_per_24h)), "fa_per_24h does not match"),
])
def test_invalid_events_are_refused(break_it, message):
    with pytest.raises(SystemExit, match=message):
        E.run(break_it(fake_events()))


def test_official_cohort_requires_43_patients_and_774_rows():
    with pytest.raises(SystemExit, match="43 patients and 774 rows"):
        E.run(fake_events(n=44), require_primary=True)
    assert E.run(fake_events(n=43), require_primary=True)["sensitivity"]["1"]["levels"]["generic"]["n_patients"] == 43


def test_wrong_hash_rejected_before_reading_or_writing(tmp_path, monkeypatch):
    source = tmp_path / "events.csv"
    source.write_text("not frozen")
    out = tmp_path / "event_ci.json"
    monkeypatch.setattr(sys, "argv", ["event_ci.py", "--events", str(source), "--out", str(out)])
    with pytest.raises(SystemExit, match="Refusing unverified A7 events.csv"):
        E.main()
    assert not out.exists()


def test_commit_lookup_uses_script_repository_not_cwd(tmp_path, monkeypatch):
    # The script's own location is used for -C, even if the invocation CWD differs.
    import subprocess
    class Result:
        returncode = 0
        stdout = ""
    calls = []
    def fake_run(argv, **kwargs):
        calls.append(argv)
        r = Result()
        if argv[-1] == "--show-toplevel":
            r.stdout = str(Path(E.__file__).resolve().parents[2]) + "\n"
        else:
            r.stdout = "a" * 40 + "\n"
        return r
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    assert E.code_commit_from_script_repo() == "a" * 40
    assert all("-C" in c for c in calls)


def test_commit_lookup_failure_is_not_silent(monkeypatch):
    import subprocess
    class Result:
        returncode = 1
        stdout = ""
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: Result())
    with pytest.raises(SystemExit, match="could not verify Git repository root"):
        E.code_commit_from_script_repo()


def test_json_serialization_rejects_nan():
    import json
    with pytest.raises(ValueError):
        json.dumps({"bad": float("nan")}, allow_nan=False)
