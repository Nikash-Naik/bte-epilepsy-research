"""The event figure plots only the verified frozen event_ci.json unless --exploratory is given."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_event_sens_vs_fa as p  # noqa: E402

TARGETS = ("1", "2", "5")
LEVELS = ("generic", "personalized", "background_only", "other_patient", "threshold_only")


def event_ci(**over):
    lv = {"mean": 0.5, "median": 0.5, "n_patients": 43, "n_undefined": 0, "bootstrap_ci95_mean": [0.4, 0.6]}
    metrics = {m: {t: {"levels": {v: dict(lv) for v in LEVELS}} for t in TARGETS}
               for m in ("sensitivity", "fa_per_24h")}
    ec = {"events_sha256": p.FROZEN_EVENTS_SHA256, "frozen_input_sha256_verified": True,
          "n_patients": 43, "metrics": metrics}
    ec.update(over)
    return ec


def write(tmp_path, ec):
    f = tmp_path / "event_ci.json"
    f.write_text(json.dumps(ec))
    return f


def test_official_input_plots_and_says_verified(tmp_path):
    p.main([str(write(tmp_path, event_ci())), str(tmp_path / "out")])
    md = (tmp_path / "out" / "event_sens_vs_fa_table.md").read_text()
    assert "verified" in md and "not comparisons at a fixed false-alarm rate" in md
    assert (tmp_path / "out" / "figs" / "event_sens_vs_fa.png").exists()


@pytest.mark.parametrize("over", [
    {"events_sha256": "0" * 64},
    {"frozen_input_sha256_verified": False},
    {"frozen_input_sha256_verified": None},
    {"n_patients": 42},
])
def test_wrong_provenance_is_refused(tmp_path, over):
    with pytest.raises(SystemExit, match="Not the official A7 event_ci.json"):
        p.main([str(write(tmp_path, event_ci(**over))), str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_exploratory_flag_labels_output(tmp_path):
    p.main([str(write(tmp_path, event_ci(events_sha256="0" * 64))), str(tmp_path / "out"), "--exploratory"])
    md = (tmp_path / "out" / "event_sens_vs_fa_table.md").read_text()
    assert md.startswith("Source: EXPLORATORY")
    assert p.FROZEN_EVENTS_SHA256[:8] not in md


def test_csv_needs_exploratory_flag(tmp_path):
    f = tmp_path / "zip.csv"
    f.write_text("variant,target_fa_per_24h,metric,mean_patient_level,ci95_mean_lower,ci95_mean_upper\n")
    with pytest.raises(SystemExit, match="--exploratory"):
        p.main([str(f), str(tmp_path / "out")])
