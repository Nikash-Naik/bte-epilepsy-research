"""REVIEW ONLY: certified interval-pruned exact A7 calibration.

This is an ALTERNATIVE solver for already-authorized, calibration-only scores.
It does not open files, touch T_k, choose model parameters, or alter the
frozen threshold_calibration.py implementation.

Proof of range skipping (not a monotonicity assumption): At any cutoff
c in [lo,hi], all windows with smoothed scores >=hi MUST be hits and no
windows with scores <lo can be hits. Build each maximal D9 potential episode
using possible hits (scores>=lo) and the 1.5-second continuity rule.
For any potential episode P containing a guaranteed hit, some A6-accepted
episode must have its END in the interval
    (P.start_center - 300s - tolerance, P.last_window_end].
If the guaranteed hit's actual episode is accepted, its end is in P; if
that episode is rejected, an earlier accepted episode ends within 300s
before the rejected episode's start. Because accepted episodes are
chronological and refractory uses the previous accepted END, this proves
the witness interval. Every set of disjoint witness intervals therefore
requires distinct accepted episodes, each yielding >=1 A6 alarm even after
postprocessing. Selecting disjoint witness intervals greedily yields a
certified lower bound for EVERY cutoff in [lo,hi].

Thus if the number of disjoint witness intervals exceeds the allowed alarm
cap, the ENTIRE interval is infeasible and may be skipped exactly. Ambiguous
intervals are subdivided left-first; every final candidate is scored with
A6-equivalent exact counting. Final selected candidates are crosschecked via
event_scorer.alarms_from_smoothed (the independent Python postprocessor).

Worst-case complexity remains large: certification is exact but it does NOT
promise production-scale speedups on adversarial/non-prunable score arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from math import floor, isfinite
from typing import Mapping, Sequence

import numpy as np

try:
    from .event_scorer import RunWindows, smooth_run
    from . import threshold_calibration as _tc
except ImportError:
    from event_scorer import RunWindows, smooth_run
    import threshold_calibration as _tc

CalibrationResult = _tc.CalibrationResult
_count_python = _tc._count_python
_count_exact_fast = getattr(_tc, "_count_exact_fast", None)
_flatten = _tc._flatten
njit = _tc.njit

# Conservative strict temporal separation. Do not relax without A6 review.
INDEPENDENT_GAP_S = 301.0 + 1e-8
TARGETS = (1, 2, 5)


# Numba jit is optional for synthetic tests but required for large inputs.
def _range_lower_bound_python(starts, scores, offsets, lo: float, hi: float, cap: int) -> int:
    """Count temporally disjoint mandatory-alarm-end witness intervals."""
    total = 0
    for run in range(len(offsets) - 1):
        inside = False
        witnessed = False
        episode_start = 0.0
        episode_end = 0.0
        previous_hit_start = 0.0
        last_selected_witness_end = -1e300
        for j in range(int(offsets[run]), int(offsets[run+1])):
            if scores[j] < lo:
                continue
            start = starts[j]
            if inside and start-previous_hit_start > 1.5:
                if witnessed and episode_start - 300.0 - 1e-8 > last_selected_witness_end:
                    total += 1
                    last_selected_witness_end = episode_end
                    if total > cap:
                        return total
                inside = False
            if not inside:
                inside = True
                witnessed = False
                episode_start = start + 1.0
            episode_end = start + 2.0
            if scores[j] >= hi:
                witnessed = True
            previous_hit_start = start
        if inside and witnessed and episode_start-300.0-1e-8 > last_selected_witness_end:
            total += 1
            if total > cap:
                return total
    return total


if njit is not None:
    @njit(cache=True)
    def _range_lower_bound_fast(starts, scores, offsets, lo, hi, cap):
        total = 0
        for run in range(len(offsets) - 1):
            inside = False
            witnessed = False
            episode_start = 0.0
            episode_end = 0.0
            previous_hit_start = 0.0
            last_selected_witness_end = -1e300
            for j in range(offsets[run], offsets[run+1]):
                if scores[j] < lo:
                    continue
                start = starts[j]
                if inside and start-previous_hit_start > 1.5:
                    if witnessed and episode_start-300.0-1e-8 > last_selected_witness_end:
                        total += 1
                        last_selected_witness_end = episode_end
                        if total > cap:
                            return total
                    inside = False
                if not inside:
                    inside = True
                    witnessed = False
                    episode_start = start + 1.0
                episode_end = start + 2.0
                if scores[j] >= hi:
                    witnessed = True
                previous_hit_start = start
            if inside and witnessed and episode_start-300.0-1e-8 > last_selected_witness_end:
                total += 1
                if total > cap:
                    return total
        return total
else:
    _range_lower_bound_fast = None


@dataclass
class SearchAudit:
    target: int
    cap: int
    n_smoothed_windows: int
    n_distinct_candidates: int
    certified_first_candidate: float
    initial_candidate_rank: int
    selected_candidate_rank: int = -1
    intervals_pruned: int = 0
    candidate_positions_pruned: int = 0
    lower_bound_checks: int = 0
    exact_count_checks: int = 0
    scorer: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _island_floor(starts: np.ndarray, scores: np.ndarray,
                  offsets: np.ndarray, cap: int) -> float:
    """In-repository self-certified QC-island floor; no unverified CSV shortcut."""
    maxima = []
    for run in range(len(offsets) - 1):
        first, last = int(offsets[run]), int(offsets[run+1])
        if first == last:
            continue
        row_starts = starts[first:last]
        row_scores = scores[first:last]
        breaks = np.flatnonzero(np.diff(row_starts) > INDEPENDENT_GAP_S) + 1
        boundaries = np.r_[0, breaks, len(row_starts)]
        maxima.extend(float(row_scores[boundaries[j]:boundaries[j+1]].max())
                      for j in range(len(boundaries) - 1))
    if len(maxima) <= cap:
        return 0.0
    m = np.asarray(maxima, dtype=np.float64)
    pivot = len(m) - cap - 1
    return float(np.nextafter(float(np.partition(m, pivot)[pivot]), np.inf))


def search_smoothed(smoothed_runs: Mapping[str, tuple[Sequence[float], Sequence[float]]], *,
                    calibration_hours: float, cutoff_source: str,
                    targets: tuple[int, ...] = TARGETS,
                    allow_over_one: bool = False,
                    engine: str = "auto", max_lower_bound_checks: int = 10_000,
                    max_exact_checks: int = 10_000) -> tuple[list[CalibrationResult], list[SearchAudit]]:
    """Certified exact A7 search on PRE-SMOOTHED, earlier calibration runs.

    Caller must preserve run and patient boundaries and obtain independently
    audited eligible hours. This method does no archive verification itself.
    `engine` is 'auto', 'numba', or 'python'; Python refuses large workloads.
    """
    if not isfinite(calibration_hours) or calibration_hours <= 0:
        raise ValueError("positive audited calibration_hours required")
    if not cutoff_source or not cutoff_source.strip():
        raise ValueError("cutoff_source/provenance required")
    if not targets or len(set(targets)) != len(targets) or any(t not in TARGETS for t in targets):
        raise ValueError("targets must be distinct members of frozen (1,2,5)")
    if engine not in ("auto", "python", "numba"):
        raise ValueError("engine must be auto, python, or numba")
    if max_lower_bound_checks <= 0 or max_exact_checks <= 0:
        raise ValueError("positive safety budgets required")
    use_numba = engine == "numba" or (engine == "auto" and njit is not None)
    if use_numba and njit is None:
        raise RuntimeError("Numba required for engine='numba'")

    runs = []
    for key, (starts, scores) in smoothed_runs.items():
        st = np.asarray(starts, dtype=np.float64)
        sm = np.asarray(scores, dtype=np.float64)
        if len(st) != len(sm) or st.ndim != 1 or sm.ndim != 1:
            raise ValueError(f"{key}: invalid start/score shape")
        if not np.isfinite(st).all() or not np.isfinite(sm).all():
            raise ValueError(f"{key}: nonfinite pre-smoothed input")
        if (np.diff(st) <= 0).any():
            raise ValueError(f"{key}: timestamps not strictly increasing")
        if ((sm < 0) | (sm > 1)).any():
            raise ValueError(f"{key}: pre-smoothed scores outside [0,1]")
        runs.append((st, sm))
    if not runs or not any(len(st) for st, _ in runs):
        raise ValueError("no valid calibration scores")

    starts, scores, offsets = _flatten(runs)
    if not use_numba and len(scores) > 5000:
        raise RuntimeError("Review Python engine refuses >5000 windows; use Numba")

    distinct = np.unique(scores)
    candidates = np.unique(np.r_[0.0, np.nextafter(distinct, np.inf)])
    if not allow_over_one:
        candidates = candidates[candidates <= 1.0]
    if not len(candidates):
        raise RuntimeError("No feasible cutoff in [0,1]")

    st_by_run = [st for st, _ in runs]
    sm_by_run = [sm for _, sm in runs]
    exact_cache: dict[tuple[int, int], int] = {}
    answers = {}
    audits = {}
    n_candidate = len(candidates)

    for target in sorted(targets):
        cap = floor(target * calibration_hours / 24.0 + 1e-12)
        first = _island_floor(starts, scores, offsets, cap)
        start_rank = int(np.searchsorted(candidates, first, side="left"))
        audit = SearchAudit(target, cap, len(scores), n_candidate,
                            first, start_rank, scorer="numba" if use_numba else "python")
        if start_rank >= n_candidate:
            raise RuntimeError("No feasible cutoff in [0,1]. A >1 sentinel requires team approval")

        # All-zero alarm budget: independently verified shortcut, same as the
        # existing local A7 code. Still check the final A6 Python count.
        if cap == 0:
            cutoff = float(np.nextafter(np.max(scores), np.inf))
            if cutoff > 1.0 and not allow_over_one:
                raise RuntimeError("No feasible cutoff in [0,1]. A >1 sentinel requires team approval")
            rank = int(np.searchsorted(candidates, cutoff))
            if rank == n_candidate or candidates[rank] != cutoff:
                raise AssertionError("zero-alarm cutoff absent from candidates")
            if _count_python(st_by_run, sm_by_run, cutoff) != 0 or _count_python(st_by_run, sm_by_run, float(np.max(scores))) < 1:
                raise AssertionError("zero-alarm boundary disagrees with independent A6 scorer")
            count = 0
            audit.exact_count_checks += 2
        else:
            def exact_at(i: int) -> int:
                key = (i, cap)
                if key not in exact_cache:
                    c = float(candidates[i])
                    if use_numba:
                        count = int(_count_exact_fast(starts, scores, offsets, c, cap))
                    else:
                        count = int(_count_python(st_by_run, sm_by_run, c))
                    exact_cache[key] = count
                    audit.exact_count_checks += 1
                    if audit.exact_count_checks > max_exact_checks:
                        raise RuntimeError("Exact-check safety budget exceeded; no cutoff reported")
                return exact_cache[key]

            # Search left-to-right, proving entire infeasible ranges before
            # dropping them. Never infer feasibility from monotonic counts.
            rank = -1
            stack = [(start_rank, n_candidate - 1)]
            while stack:
                lo, hi = stack.pop()
                if lo > hi:
                    continue
                audit.lower_bound_checks += 1
                if audit.lower_bound_checks > max_lower_bound_checks:
                    raise RuntimeError("Range-certificate safety budget exceeded; no cutoff reported")
                func = _range_lower_bound_fast if use_numba else _range_lower_bound_python
                lower = int(func(starts, scores, offsets, float(candidates[lo]),
                                 float(candidates[hi]), cap))
                if lower > cap:
                    audit.intervals_pruned += 1
                    audit.candidate_positions_pruned += hi-lo+1
                    continue
                if exact_at(lo) <= cap:
                    rank = lo
                    break
                if lo == hi:
                    continue
                mid = lo + (hi-lo)//2
                # Stack LIFO: explore left half before the right half.
                stack.append((mid+1, hi))
                stack.append((lo+1, mid))
            if rank < 0:
                raise RuntimeError("No feasible cutoff in [0,1]. A >1 sentinel requires team approval")
            cutoff = float(candidates[rank])
            count = int(_count_python(st_by_run, sm_by_run, cutoff))
            audit.exact_count_checks += 1
            if count > cap:
                raise AssertionError("Fast counter disagrees with independent A6 scorer")
        audit.selected_candidate_rank = rank
        answers[target] = CalibrationResult(target, cutoff, 24.0*count/calibration_hours,
                                             int(count), calibration_hours, cutoff_source, rank)
        audits[target] = audit
    return [answers[t] for t in targets], [audits[t] for t in targets]


def search_windows(windows_by_run: Mapping[str, RunWindows], **kwargs):
    """Apply the repository's frozen D9 causal smoother exactly once per run."""
    return search_smoothed({key: smooth_run(w) for key, w in windows_by_run.items()}, **kwargs)
