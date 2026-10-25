"""Small-data regression tests for cohort, period and chronology checks."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_core():
    # Training requires pyarrow; these tests use synthetic in-memory batches.
    modules = {}
    if importlib.util.find_spec("pyarrow") is None:
        arrow = types.ModuleType("pyarrow")
        arrow.__path__ = []
        arrow.__version__ = "0.0.0"
        modules["pyarrow"] = arrow
        modules["pyarrow.parquet"] = types.ModuleType("pyarrow.parquet")
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location(
            "test_target_task3", ROOT / "task3_k1_personalization.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


class CohortAndGapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = load_core()

    def valid_holdout_ids(self):
        excluded = set(self.t.A) | set(self.t.B)
        return [f"sub-{i:03d}" for i in range(1, 126)
                if f"sub-{i:03d}" not in excluded][:42]

    def test_primary_list_accepts_42_disjoint_patients(self):
        ids = self.valid_holdout_ids()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "primary.txt"
            p.write_text("\n".join(ids))
            result = self.t.read_primary_ids(p)
            self.assertEqual(result["primary_n"], 42)
            self.assertEqual(result["status"], "verified_against_supplied_file")

    def test_primary_list_rejects_overlap_and_wrong_count(self):
        ids = self.valid_holdout_ids()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "primary.txt"
            p.write_text("\n".join(ids[:-1] + [self.t.A[0]]))
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.t.read_primary_ids(p)
            p.write_text("\n".join(ids[:-1]))
            with self.assertRaisesRegex(ValueError, "42"):
                self.t.read_primary_ids(p)

    def test_timestamp_manifest_flags_reversed_run_order(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "runs.csv"
            p.write_text(
                "patient,run,start_time\n"
                "sub-008,1,2026-01-02T00:00:00Z\n"
                "sub-008,2,2026-01-01T00:00:00Z\n"
            )
            manifest = self.t.load_run_start_manifest(p)
            files = [Path("sub-008_run-01_events.tsv"),
                     Path("sub-008_run-02_events.tsv")]
            with patch.object(self.t, "RUN_START_MANIFEST", manifest):
                with self.assertRaisesRegex(RuntimeError, "not chronological"):
                    self.t.check_patient_run_order("sub-008", files)

    def test_only_whole_recordings_after_six_hours_are_scored(self):
        gap = self.t.GAP_SECONDS
        runs = [
            {"number": 1, "start": 0, "end": 120, "side": "left"},
            {"number": 2, "start": 120, "end": gap + 200, "side": "left"},
            {"number": 3, "start": gap + 200, "end": gap + 400,
             "side": "left"},
        ]
        seizures = [
            {"begin": 30, "end": 60, "run": 1},
            {"begin": gap + 250, "end": gap + 270, "run": 3},
        ]
        with patch.object(self.t, "intervals_for_patient", return_value=(runs, seizures)):
            plan, reason = self.t.plan_patient("sub-008")
        self.assertIsNone(reason)
        self.assertEqual([r["number"] for r in plan["later_runs"]], [3])
        self.assertEqual(plan["cutoff"], 60 + gap)

    def test_background_through_first_seizure_recording_is_preserved(self):
        # The written protocol includes background through the end of the
        # first seizure's recording and masks later seizures in that recording.
        t = self.t
        first = {"begin": 10.0, "end": 20.0}
        run = {"start": 0.0, "features": Path("fake.parquet")}
        plan = {"patient": "sub-008", "first": first,
                "personal_runs": [run],
                "extra": [{"begin": 110.0, "end": 120.0}]}
        starts = np.array([0, 10, 30, 90, 180], dtype=float)
        ends = starts + 2
        labels = np.array([0, 1, 0, 1, 0])
        obj = {**{c: np.ones(len(labels)) for c in t.COLS},
               "label": labels,
               "window_start_sec": starts, "window_end_sec": ends}
        class Batch:
            def to_pydict(self):
                return obj
        with patch.object(t, "batches", return_value=iter([Batch()])):
            x, y, pos, neg = t.load_personalization(plan)
        self.assertEqual((pos, neg), (1, 3))
        self.assertEqual(len(x), 4)


if __name__ == "__main__":
    unittest.main()
