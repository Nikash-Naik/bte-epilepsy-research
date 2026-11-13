"""SeizeIT2 prereg-v1.1 A7 cutoff selector CANDIDATE (requires team review).

Unlike a monotone threshold approximation, this searches ALL finite score-induced
cutoff transitions in increasing order. Postprocessed false-alarm counts are not
assumed monotone as the threshold changes (refractory + merge/split).

IMPORTANT: P_k inputs must contain ONLY eligible personalization-period
background windows, with masked/seizure windows absent, and proven non-test
provenance. For generic baseline, use separate training-fold background.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

import numpy as np

try:
    from .event_scorer import RunWindows, alarms_from_smoothed, smooth_run
except ImportError:
    from event_scorer import RunWindows, alarms_from_smoothed, smooth_run

TARGETS = (1, 2, 5)


@dataclass(frozen=True)
class CalibrationResult:
    target_fa_per_24h: int
    cutoff: float
    calibration_fa_per_24h: float
    calibration_alarm_count: int
    calibration_hours: float
    cutoff_source: str
    candidate_rank: int


def calibrate_thresholds(windows_by_run: Mapping[str, RunWindows], *,
                         calibration_hours: float, cutoff_source: str,
                         targets: tuple[int, ...] = TARGETS) -> list[CalibrationResult]:
    """Find each target's LOWEST finite-float threshold meeting A7.

    `calibration_hours` is sum of recorded background hours eligible for this
    calibration; NOT the number of scored 2 s windows / 3600. The caller is
    responsible for QC and P_k masks. A cutoff >1 may be used only as the
    smallest float above 1 to achieve zero alarms, and must be team-reviewed.
    """
    if not isfinite(calibration_hours) or calibration_hours <= 0:
        raise ValueError("calibration_hours must be positive")
    if not cutoff_source or not cutoff_source.strip():
        raise ValueError("cutoff_source/provenance must be supplied")
    if not targets or any(t not in TARGETS for t in targets):
        raise ValueError("targets must be among frozen (1,2,5)")
    smooth_runs = {run: smooth_run(w) for run, w in windows_by_run.items()}
    values = [v for _, scores in smooth_runs.values() for v in scores]
    if not values:
        raise ValueError("no usable calibration window scores")
    value_arr = np.asarray(values, dtype=float)
    if np.any((value_arr < -1e-10) | (value_arr > 1 + 1e-10)):
        raise ValueError("expected LightGBM probabilities within [0,1]")

    # Every change in >= cutoff occurs immediately above an observed smoothed
    # probability. Including 0 ensures the lowest physically meaningful cutoff
    # is checked. This enumerates ALL representable changes (not a tunable grid).
    cuts = np.unique(np.r_[0.0, np.nextafter(value_arr, np.inf)])
    found: dict[int, CalibrationResult] = {}
    for rank, cutoff in enumerate(cuts):
        n = sum(len(alarms_from_smoothed(starts, smoothed, float(cutoff)))
                for starts, smoothed in smooth_runs.values())
        fa = 24.0 * n / calibration_hours
        for target in targets:
            if target not in found and fa <= target + 1e-12:
                found[target] = CalibrationResult(
                    target, float(cutoff), fa, n, calibration_hours,
                    cutoff_source, rank)
        if len(found) == len(set(targets)):
            break
    if len(found) != len(set(targets)):
        raise RuntimeError("no admissible cutoff found; check calibration inputs")
    return [found[t] for t in targets]
