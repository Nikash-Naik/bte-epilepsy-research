"""Frozen A7 threshold calibration (candidate for independent review).

Exact ascending search over *all distinct score-induced cutoffs*, not a
heuristic grid and NOT monotonic binary search. For production-scale inputs,
Numba compiles the per-cutoff alarm counter. Both implementations invoke the
approved D9 temporal rules and A6's post-refractory split convention.

SECURITY: Call only with permissible, earlier calibration data; test scores
must never appear here. Caller supplies externally audited background hours.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite
from typing import Mapping

import numpy as np

try:
    from .event_scorer import RunWindows, alarms_from_smoothed, smooth_run
except ImportError:
    from event_scorer import RunWindows, alarms_from_smoothed, smooth_run

try:
    from numba import njit
except ImportError:
    njit = None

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


def _count_python(starts_runs, smooth_runs, cutoff: float) -> int:
    return sum(len(alarms_from_smoothed(starts, scores, cutoff))
               for starts, scores in zip(starts_runs, smooth_runs))


# A6 final alarm count is exact without merging: accepted D9 episodes have
# start >= previous accepted END +300s, so the 90s merge can never trigger.
# A run is independent of every other run, including the refractory state.
if njit is not None:
    @njit(cache=True)
    def _count_exact_fast(starts, scores, offsets, cutoff, stop_after):
        total = 0
        for run in range(len(offsets)-1):
            last_end = -1e300
            inside = False
            episode_start = 0.0
            episode_end = 0.0
            prev_start = -1e300
            for j in range(offsets[run], offsets[run+1]):
                start = starts[j]
                hit = scores[j] >= cutoff
                gap = start-prev_start > 1.5
                if inside and (not hit or gap):
                    if episode_start >= last_end + 300.0 - 1e-9:
                        duration = episode_end - episode_start
                        # A6 splits >300s after D9; mathematical ceil(duration/300).
                        n_pieces = int(np.ceil(duration/300.0))
                        if n_pieces < 1:
                            n_pieces = 1
                        total += n_pieces
                        last_end = episode_end
                        if total > stop_after:
                            return total
                    inside = False
                if hit and not inside:
                    inside = True
                    episode_start = start + 1.0
                if hit:
                    episode_end = start + 2.0
                prev_start = start
            if inside and episode_start >= last_end + 300.0 - 1e-9:
                n_pieces = int(np.ceil((episode_end-episode_start)/300.0))
                if n_pieces < 1:
                    n_pieces = 1
                total += n_pieces
                if total > stop_after:
                    return total
        return total

    @njit(cache=True)
    def _sweep_fast(starts, scores, offsets, cutoffs, caps):
        # caps and targets are always sorted ascending by caller.
        counts = np.full(len(caps), -1, np.int64)
        ranks = np.full(len(caps), -1, np.int64)
        unfinished = len(caps)
        for ci in range(len(cutoffs)):
            # Only evaluate enough alarms to rule out all remaining targets.
            max_cap = -1
            for k in range(len(caps)):
                if ranks[k] < 0 and caps[k] > max_cap:
                    max_cap = caps[k]
            n = _count_exact_fast(starts, scores, offsets, cutoffs[ci], max_cap)
            for k in range(len(caps)):
                if ranks[k] < 0 and n <= caps[k]:
                    ranks[k] = ci
                    counts[k] = n
                    unfinished -= 1
            if unfinished == 0:
                break
        return ranks, counts


def _flatten(runs):
    starts, scores, offsets = [], [], [0]
    for st, sm in runs:
        starts.append(st)
        scores.append(sm)
        offsets.append(offsets[-1]+len(st))
    return (np.concatenate(starts).astype(np.float64),
            np.concatenate(scores).astype(np.float64),
            np.asarray(offsets, dtype=np.int64))


def calibrate_thresholds(windows_by_run: Mapping[str, RunWindows], *,
                         calibration_hours: float, cutoff_source: str,
                         targets: tuple[int, ...] = TARGETS,
                         engine: str = "auto", allow_over_one: bool = False
                         ) -> list[CalibrationResult]:
    """Exact minimum cutoffs meeting the frozen A7 1/2/5 FA-per-24h rates.

    `calibration_hours` MUST come from audited eligible recorded duration,
    NEVER inferred from overlapping windows or their number. The cache and
    test predictions must not enter this function. `allow_over_one` is OFF by
    default pending team approval of the no-alarms sentinel convention.
    `engine` may be 'python', 'numba', or 'auto'; no approximate fallback.
    """
    if not isfinite(calibration_hours) or calibration_hours <= 0:
        raise ValueError("positive audited calibration_hours required")
    if not cutoff_source or not cutoff_source.strip():
        raise ValueError("cutoff_source/provenance required")
    if not targets or len(set(targets)) != len(targets) or any(t not in TARGETS for t in targets):
        raise ValueError("targets must be distinct members of frozen (1,2,5)")
    if engine not in {"python", "numba", "auto"}:
        raise ValueError("engine must be python, numba, or auto")
    runs = [smooth_run(w) for w in windows_by_run.values()]
    if not any(len(x[0]) for x in runs):
        raise ValueError("no valid calibration scores")
    values = np.concatenate([sm for _, sm in runs if len(sm)])
    if np.any((values < 0) | (values > 1)):
        raise ValueError("LightGBM probabilities must be in [0,1]")
    if np.any(~np.isfinite(values)):
        raise ValueError("nonfinite smoothed score")
    # D7: threshold changes only directly after an observed smoothed value;
    # exact exhaustive search, not Youden's J, a quantile or a 1000-point grid.
    candidates = np.unique(np.r_[0.0, np.nextafter(values, np.inf)])
    if not allow_over_one:
        candidates = candidates[candidates <= 1.0]
    sorted_targets = tuple(sorted(targets))
    caps = [floor(t * calibration_hours / 24.0 + 1e-12) for t in sorted_targets]
    use_numba = (engine == "numba" or (engine == "auto" and njit is not None))
    if use_numba and njit is None:
        raise RuntimeError("Numba is not installed; install numba for production exact search")
    if not use_numba and sum(len(st) for st, _ in runs) > 5000:
        raise RuntimeError("Production exact search requires numba; refusing slow O(N²) fallback")
    if use_numba:
        starts, scores, offsets = _flatten(runs)
        ranks, counts = _sweep_fast(starts, scores, offsets, candidates, np.asarray(caps, dtype=np.int64))
    else:
        ranks = np.full(len(caps), -1, dtype=int)
        counts = np.full(len(caps), -1, dtype=int)
        for i, cutoff in enumerate(candidates):
            count = _count_python([p[0] for p in runs], [p[1] for p in runs], float(cutoff))
            for j, cap in enumerate(caps):
                if ranks[j] < 0 and count <= cap:
                    ranks[j], counts[j] = i, count
            if (ranks >= 0).all():
                break
    if (ranks < 0).any():
        raise RuntimeError("No feasible cutoff in [0,1]. A score >1 sentinel requires explicit team approval")
    answer = {}
    for t, rank, count in zip(sorted_targets, ranks, counts):
        cutoff = float(candidates[rank])
        # Final independent cross-check with the actual A6 episode algorithm.
        verified = _count_python([p[0] for p in runs], [p[1] for p in runs], cutoff)
        if verified != count:
            raise AssertionError(f"Numba and A6 disagree for target {t}: {count} vs {verified}")
        answer[t] = CalibrationResult(t, cutoff, 24.0 * count/calibration_hours,
                                      int(count), calibration_hours, cutoff_source, int(rank))
    return [answer[t] for t in targets]
