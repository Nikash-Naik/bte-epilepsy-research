"""SeizeIT2 A6 scorer implementation CANDIDATE (requires team review).

Implements docs/event_scorer_spec.md v4 / prereg-v1.1 A3d,A5-A7.
Uses the repository's APPROVED D9 functions from src/alarm_postprocessing.py;
this module itself is NOT approved until independently reviewed.

Caller must supply run-specific seizure intervals, recorded hours and QC metadata.
No test data are used for threshold selection in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping, Sequence

import numpy as np

try:
    from .alarm_postprocessing import causal_smooth, refractory_filter
except ImportError:  # supports PYTHONPATH=src
    from alarm_postprocessing import causal_smooth, refractory_filter

SMOOTH_WINDOWS = 30
MAX_GAP_SECONDS = 1.5
REFRACTORY_SECONDS = 300.0
MERGE_GAP_SECONDS = 90.0
MAX_ALARM_SECONDS = 300.0
PRE_TOLERANCE_SECONDS = 30.0
POST_TOLERANCE_SECONDS = 60.0
WIN_SECONDS = 2.0
WIN_CENTER_OFFSET = 1.0


@dataclass(frozen=True, order=True)
class Interval:
    start: float
    end: float

    def __post_init__(self) -> None:
        if not (isfinite(self.start) and isfinite(self.end)) or self.end < self.start:
            raise ValueError(f"invalid interval: {self}")


@dataclass(frozen=True)
class Seizure:
    """A test-period seizure; caller explicitly marks excluded/dropped status.

    straddles_start: seizure starts before test-period boundary (A3d).
    fully_dropped: no usable EEG window overlaps the seizure (D2b).
    """
    onset: float
    offset: float
    straddles_start: bool = False
    fully_dropped: bool = False

    def __post_init__(self) -> None:
        Interval(self.onset, self.offset)


@dataclass(frozen=True)
class RunWindows:
    """Run-specific scored windows; dropped rows can be absent or NaN.

    Starts are SECONDS WITHIN THIS RECORDING, not accumulated recording time;
    different runs must be supplied separately. Ordering is validated.
    """
    starts: Sequence[float]
    scores: Sequence[float]


def _valid_scores(windows: RunWindows) -> tuple[np.ndarray, np.ndarray]:
    starts = np.asarray(windows.starts, dtype=float)
    scores = np.asarray(windows.scores, dtype=float)
    if starts.ndim != 1 or scores.ndim != 1 or len(starts) != len(scores):
        raise ValueError("starts and scores must be aligned 1D arrays")
    if not np.isfinite(starts).all():
        raise ValueError("window starts must be finite")
    if (np.diff(starts) <= 0).any():
        raise ValueError("starts must be strictly increasing within each run")
    if np.isinf(scores).any():
        raise ValueError("scores cannot contain infinity (use NaN for dropped windows)")
    mask = np.isfinite(scores)
    return starts[mask], scores[mask]


def smooth_run(windows: RunWindows) -> tuple[np.ndarray, np.ndarray]:
    starts, scores = _valid_scores(windows)
    if not len(starts):
        return starts, scores
    # Reuse approved D9, including partial averages and QC-gap resets.
    smooth = np.asarray(causal_smooth(starts, scores, SMOOTH_WINDOWS), dtype=float)
    if len(smooth) != len(starts) or not np.isfinite(smooth).all():
        raise ValueError("D9 smoother produced invalid output")
    return starts, smooth


def episodes_from_smoothed(starts: Sequence[float], smooth: Sequence[float],
                           cutoff: float) -> list[Interval]:
    """D1: first window CENTRE through last window END; D2 ends episodes at QC gaps."""
    if not isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    starts = np.asarray(starts, dtype=float)
    smooth = np.asarray(smooth, dtype=float)
    if len(starts) != len(smooth):
        raise ValueError("starts and smoothed scores length mismatch")
    if not len(starts):
        return []
    if not np.isfinite(starts).all() or not np.isfinite(smooth).all():
        raise ValueError("starts/smooth must be finite; filter QC gaps before calling")
    if (np.diff(starts) <= 0).any():
        raise ValueError("starts must be time-sorted")
    up = smooth >= cutoff
    if not up.any():
        return []
    begins = up & np.r_[True, (~up[:-1] | (np.diff(starts) > MAX_GAP_SECONDS))]
    ends = up & np.r_[(~up[1:] | (np.diff(starts) > MAX_GAP_SECONDS)), True]
    return [Interval(float(starts[i] + WIN_CENTER_OFFSET), float(starts[j] + WIN_SECONDS))
            for i, j in zip(np.flatnonzero(begins), np.flatnonzero(ends))]


def _merge_split(alarms: Iterable[Interval]) -> list[Interval]:
    """D8: merge gaps STRICTLY below 90 s, then split duration STRICTLY above 300 s.

    Call for one run at a time; never concatenate runs.
    """
    sorted_alarms = sorted(alarms, key=lambda a: (a.start, a.end))
    merged: list[Interval] = []
    for alarm in sorted_alarms:
        if merged and alarm.start - merged[-1].end < MERGE_GAP_SECONDS:
            prev = merged.pop()
            merged.append(Interval(prev.start, max(prev.end, alarm.end)))
        else:
            merged.append(alarm)
    pieces: list[Interval] = []
    for alarm in merged:
        t = alarm.start
        while alarm.end - t > MAX_ALARM_SECONDS:
            pieces.append(Interval(t, t + MAX_ALARM_SECONDS))
            t += MAX_ALARM_SECONDS
        if alarm.end > t or not pieces:
            pieces.append(Interval(t, alarm.end))
    return pieces


def postprocess_episodes(episodes: Iterable[Interval]) -> list[Interval]:
    """Apply APPROVED D9 refractory, followed by A6 merge/split, for one run."""
    ordered = sorted(episodes, key=lambda a: (a.start, a.end))
    raw = [(x.start, x.end) for x in ordered]
    accepted = refractory_filter(np.asarray(raw, dtype=float).reshape(-1, 2), REFRACTORY_SECONDS)
    return _merge_split(Interval(float(a), float(b)) for a, b in accepted)


def alarms_for_run(windows: RunWindows, cutoff: float) -> list[Interval]:
    starts, smoothed = smooth_run(windows)
    return alarms_from_smoothed(starts, smoothed, cutoff)


def alarms_from_smoothed(starts: Sequence[float], smoothed: Sequence[float], cutoff: float) -> list[Interval]:
    return postprocess_episodes(episodes_from_smoothed(starts, smoothed, cutoff))


def score_alarm_events(alarms_by_run: Mapping[str, Sequence[Interval]],
                       seizures_by_run: Mapping[str, Sequence[Seizure]], *,
                       test_hours: float, usable_test_hours: float) -> dict:
    """Score A6 event sensitivity and false alarms, including D2b, D3, D5, D11.

    Both denominators are supplied from frozen recording/QC metadata, never
    inferred from (potentially QC-filtered and 50%-overlapping) score rows.
    Seizures' straddles_start and fully_dropped flags must be supplied by
    the caller from event annotations and QC data.
    """
    if not (isfinite(test_hours) and test_hours > 0):
        raise ValueError("test_hours must be positive recorded hours")
    if not (isfinite(usable_test_hours) and 0 < usable_test_hours <= test_hours + 1e-8):
        raise ValueError("usable_test_hours must be positive and <= test_hours")
    detected, total, fully_dropped = 0, 0, 0
    false, neutral_straddle = 0, 0
    for run in set(alarms_by_run) | set(seizures_by_run):
        alarms = sorted(alarms_by_run.get(run, []))
        seizures = list(seizures_by_run.get(run, []))
        excluded = [s for s in seizures if s.straddles_start]
        included = [s for s in seizures if not s.straddles_start]
        total += len(included)
        fully_dropped += sum(s.fully_dropped for s in included)
        for seizure in included:
            # SzCORE D5: many-to-many; a single alarm may detect multiple seizures.
            if any(a.start <= seizure.offset + POST_TOLERANCE_SECONDS
                   and a.end >= seizure.onset - PRE_TOLERANCE_SECONDS for a in alarms):
                detected += 1
        for alarm in alarms:
            if any(alarm.start <= s.offset + POST_TOLERANCE_SECONDS
                   and alarm.end >= s.onset - PRE_TOLERANCE_SECONDS for s in included):
                continue
            # A3d/D11: alarms overlapping the actual tail of a straddling
            # seizure are neutral, not detections or false alarms.
            if any(alarm.start <= s.offset and alarm.end >= s.onset for s in excluded):
                neutral_straddle += 1
            else:
                false += 1
    denom_seen = total - fully_dropped
    return {
        "n_seizures": total,
        "n_seizures_fully_dropped": fully_dropped,
        "n_detected": detected,
        "sensitivity": detected / total if total else float("nan"),
        "sensitivity_seen_only": (
            sum(any(a.start <= s.offset + POST_TOLERANCE_SECONDS
                    and a.end >= s.onset - PRE_TOLERANCE_SECONDS
                    for a in alarms_by_run.get(run, []))
                for run, seizures in seizures_by_run.items()
                for s in seizures if not s.straddles_start and not s.fully_dropped) / denom_seen
            if denom_seen else float("nan")
        ),
        "n_false_alarms": false,
        "n_neutral_straddle_alarms": neutral_straddle,
        "test_hours": test_hours,
        "usable_test_hours": usable_test_hours,
        "fa_per_24h": 24 * false / test_hours,
        "fa_per_24h_usable": 24 * false / usable_test_hours,
    }


def score_runs(windows_by_run: Mapping[str, RunWindows],
               seizures_by_run: Mapping[str, Sequence[Seizure]], cutoff: float, *,
               test_hours: float, usable_test_hours: float) -> dict:
    alarms = {run: alarms_for_run(w, cutoff) for run, w in windows_by_run.items()}
    metrics = score_alarm_events(alarms, seizures_by_run,
                                test_hours=test_hours, usable_test_hours=usable_test_hours)
    metrics["cutoff"] = float(cutoff)
    return metrics
