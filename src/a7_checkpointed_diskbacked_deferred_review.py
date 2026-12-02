# VERSIONED TRAINING-ONLY FOLD-0 PARITY ENGINE (REVIEW ONLY)
# Original A7 implementation remains unchanged; new state source SHA prevents
# interchangeability with any prior Fold-1 checkpoint.
# Split-before-exact at interval width >32; empty interval guard.
"""A7 REVIEW ONLY: memory-bounded candidate preparation and resumable exact search.

For frozen generic TRAINING background only. This module never opens test/T_k,
fits a model, or edits the approved threshold_calibration implementation.
Source calibration hours and full-fold approval must be established by caller.

Exactness: generate ALL score-successor candidates, preserve ascending order,
prune only intervals with a conservative A6 mandatory-alarm lower bound,
score unpruned candidates with the Numba A6 counter, and independently check
selected cutoffs with the Python A6 episode algorithm. Alarm counts may be
NONMONOTONIC; binary search by feasibility is forbidden.

Search checkpoints are resumable. Candidate-generation staging is NOT resumable:
on failure, discard the incomplete candidate staging directory and restart
only that preparation step. No final review CSV is written until ALL targets
finish. This is a research prototype and requires team review before real
full-fold use. RSS guards are sampled, not hard operating-system limits.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite
from pathlib import Path
from typing import Sequence
import csv
import hashlib
import heapq
import json
import os
import shutil
import struct

import numpy as np

try:
    from .a7_nonzero_certified_review import _range_lower_bound_fast, _island_floor
    from .threshold_calibration import _count_exact_fast, njit
    from .event_scorer import alarms_from_smoothed
except ImportError:
    from a7_nonzero_certified_review import _range_lower_bound_fast, _island_floor
    from threshold_calibration import _count_exact_fast, njit
    from event_scorer import alarms_from_smoothed

TARGETS = (1, 2, 5)
CACHE_KIND = "A7_GENERIC_STREAMED_BACKGROUND_REVIEW_ONLY"
CACHE_STATUS = "PREPROCESSING_ONLY_FULL_FOLD_NOT_CALIBRATED"
SCHEMA = "A7_CHECKPOINTED_DISKBACKED_REVIEW_v1"
CANDIDATES = "cutoff_candidates_f64.bin"
INDEX = "candidate_index_REVIEW_ONLY.json"
STATE = "search_state_NOT_FINAL.json"
FINAL_CSV = "generic_cutoffs_CANDIDATE_REVIEW_ONLY.csv"
FINAL_MANIFEST = "generic_calibration_CANDIDATE_REVIEW_ONLY_manifest.json"
MIN_FREE_BYTES = 5 * 1024**3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def resident_bytes() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        import resource
        n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Darwin returns bytes, Linux returns KiB.
        import sys
        return int(n if sys.platform == "darwin" else n * 1024)


@dataclass
class VerifiedCache:
    starts: np.memmap
    scores: np.memmap
    offsets: np.ndarray
    manifest: dict
    manifest_sha256: str
    patient_ids: frozenset[str]


def open_full_cache(directory: Path, *, expected_fold: int | None = None,
                    expected_patients: set[str] | None = None,
                    max_rows: int = 40_000_000,
                    max_run_rows: int = 2_000_000) -> VerifiedCache:
    """Hash-check a complete, uncalibrated training-only cache. Reject partials."""
    directory = Path(directory)
    if (directory / "INCOMPLETE_NOT_A_CALIBRATION.txt").exists():
        raise ValueError("Incomplete preprocessing marker present")
    mpath = directory / "manifest.json"
    m = json.loads(mpath.read_text())
    n = m.get("background_rows_written")
    if (m.get("kind") != CACHE_KIND or m.get("status") != CACHE_STATUS
        or m.get("full_frozen_training_fold") is not True
        or m.get("no_thresholds_calculated") is not True
        or m.get("protected_Tk_accessed") is not False
        or m.get("calibration_hours") is not None
        or m.get("training_patients_processed") != 100
        or m.get("training_patients_expected") != 100
        or type(n) is not int or not (100 <= n <= max_rows)
        or m.get("expected_full_background_rows") != n
        or m.get("numerical_dtype") != "float64"
        or m.get("run_offsets_encoding") != "half-open"
        or type(m.get("fold")) is not int or m["fold"] not in range(5)
        or (expected_fold is not None and m["fold"] != expected_fold)):
        raise ValueError("Not a complete, frozen, training-only uncalibrated fold cache")
    expected_sha = m.get("outputs_sha256")
    if not isinstance(expected_sha, dict) or len(m.get("frozen_input_sha256", {})) < 4:
        raise ValueError("Missing frozen source/output hash manifest")
    paths = [directory / p for p in
             ("start_seconds_f64.bin", "d9_smoothed_generic_f64.bin", "run_offsets.jsonl")]
    for p in paths:
        if not p.is_file() or sha256(p) != expected_sha.get(p.name):
            raise ValueError(f"Cache output hash mismatch: {p.name}")
    if any(paths[j].stat().st_size != n * 8 for j in (0, 1)):
        raise ValueError("Float64 array byte lengths mismatch")
    starts = np.memmap(paths[0], mode="r", dtype="<f8", shape=(n,))
    scores = np.memmap(paths[1], mode="r", dtype="<f8", shape=(n,))
    offsets = [0]
    seen = set()
    patients = set()
    records = 0
    with paths[2].open(encoding="utf8") as stream:
        for raw in stream:
            entry = json.loads(raw)
            a, b = entry.get("start_index_inclusive"), entry.get("stop_index_exclusive")
            pid, run = entry.get("patient_id"), entry.get("run")
            if (type(a) is not int or type(b) is not int or a != offsets[-1]
                or not (a < b <= n) or b - a > max_run_rows
                or not isinstance(pid, str) or not pid
                or not isinstance(run, str) or not run
                or (pid, run) in seen):
                raise ValueError("Invalid, duplicated or oversized training run boundary")
            seen.add((pid, run))
            patients.add(pid)
            st, sc = starts[a:b], scores[a:b]
            if (not np.isfinite(st).all() or not np.isfinite(sc).all()
                or np.any(np.diff(st) <= 0)
                or np.any(sc < 0) or np.any(sc > 1)):
                raise ValueError(f"Invalid real D9 run {pid}::{run}")
            offsets.append(b)
            records += 1
    if offsets[-1] != n or records != m.get("runs_written") or len(patients) != 100:
        raise ValueError("Run coverage/count and 100 training patients do not match manifest")
    if expected_patients is not None and patients != set(expected_patients):
        raise ValueError("Training patients mismatch frozen fold assignment")
    return VerifiedCache(starts, scores, np.asarray(offsets, dtype=np.int64),
                         m, sha256(mpath), frozenset(patients))


def check_source_hashes(cache: VerifiedCache, source_paths: Sequence[Path]):
    recorded = cache.manifest["frozen_input_sha256"]
    if len({p.name for p in source_paths}) != len(source_paths):
        raise ValueError("Frozen source basenames must be distinct")
    for p in source_paths:
        if not Path(p).is_file() or sha256(p) != recorded.get(p.name):
            raise ValueError(f"Frozen input source checksum mismatch: {p.name}")


def build_candidates(cache: VerifiedCache, out_dir: Path, *, chunk_rows=1_000_000,
                     max_chunk_files=128, min_free_bytes=MIN_FREE_BYTES,
                     team_hash_binding: dict | None = None):
    """External sort ALL exact score successors into read-only float64 file.

    Only a single chunk (plus its unique values) occupies ordinary RAM.
    Staging is non-resumable, intentionally marked incomplete on failure.
    """
    n = len(cache.scores)
    if chunk_rows < 1 or (n + chunk_rows - 1) // chunk_rows > max_chunk_files:
        raise ValueError("Chunk rows/files outside safe open-file budget")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError("Candidate staging exists; never overwrite or silently resume")
    parent = out_dir.parent
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    # Worst case: chunk unique files + final unique cutoff file, 2*(n+1)*8.
    needed = (2 * (n + 1) * 8) + max(16 * chunk_rows, 16 * 1024**2)
    if shutil.disk_usage(parent).free < min_free_bytes + needed:
        raise OSError("Not enough free disk for worst-case sorting + safety reserve")
    out_dir.mkdir(mode=0o700)
    (out_dir / "INCOMPLETE_SORT_DO_NOT_USE.txt").write_text(
        "Candidate sorting incomplete; never calibrate from this directory.\n")
    chunks_dir = out_dir / "temporary_sorted_chunks"
    chunks_dir.mkdir()
    chunk_paths = []
    for i, a in enumerate(range(0, n, chunk_rows)):
        b = min(n, a + chunk_rows)
        vals = np.array(cache.scores[a:b], dtype=np.float64, copy=True)
        # Finite/range validity was established by cache validation.
        local = np.unique(vals)
        successors = np.nextafter(local, np.inf)
        successors = successors[successors <= 1.0]
        p = chunks_dir / f"chunk_{i:04d}.bin"
        successors.astype("<f8", copy=False).tofile(p)
        chunk_paths.append(p)
        del vals, local, successors
    arrays = []
    heap = []
    for i, p in enumerate(chunk_paths):
        size = p.stat().st_size // 8
        arr = (np.memmap(p, mode="r", dtype="<f8", shape=(size,))
               if size else np.empty(0, dtype=np.float64))
        arrays.append(arr)
        if size:
            heap.append((float(arr[0]), i, 0))
    heapq.heapify(heap)
    last = 0.0
    count = 1
    dest = out_dir / CANDIDATES
    with dest.open("wb", buffering=2 * 1024**2) as out:
        out.write(struct.pack("<d", 0.0))
        while heap:
            value, index, j = heapq.heappop(heap)
            if value < last:
                raise AssertionError("External candidate merge not ordered")
            if value > last:
                out.write(struct.pack("<d", value))
                last = value
                count += 1
            j += 1
            if j < len(arrays[index]):
                heapq.heappush(heap, (float(arrays[index][j]), index, j))
        out.flush()
        os.fsync(out.fileno())
    arrays.clear()
    shutil.rmtree(chunks_dir)
    if dest.stat().st_size != count * 8:
        raise AssertionError("Candidate file does not match count")
    report = {
        "schema": SCHEMA, "kind": "EXACT_CANDIDATE_INDEX_REVIEW_ONLY",
        "fold": cache.manifest["fold"],
        "cache_manifest_sha256": cache.manifest_sha256,
        "score_file_sha256": cache.manifest["outputs_sha256"]["d9_smoothed_generic_f64.bin"],
        "row_count": n, "candidate_count": count,
        "candidate_file": CANDIDATES, "candidate_sha256": sha256(dest),
        "candidate_convention": "sorted unique([0,nextafter(score,+infinity)]) clipped to <=1",
        "review_only": True, "full_fold_thresholds_selected": False,
        "team_hash_binding": team_hash_binding,
    }
    atomic_json(out_dir / INDEX, report)
    (out_dir / "INCOMPLETE_SORT_DO_NOT_USE.txt").unlink()
    return report


def open_candidates(cache: VerifiedCache, work_dir: Path, *, team_hash_binding: dict | None = None):
    if (Path(work_dir) / "INCOMPLETE_SORT_DO_NOT_USE.txt").exists():
        raise ValueError("Incomplete candidate sort marker")
    index = json.loads((Path(work_dir) / INDEX).read_text())
    n = index.get("candidate_count")
    if team_hash_binding is not None and index.get("team_hash_binding") != team_hash_binding:
        raise ValueError("Team SHA-256 binding mismatch in candidate index")
    if (index.get("schema") != SCHEMA or index.get("kind") != "EXACT_CANDIDATE_INDEX_REVIEW_ONLY"
        or index.get("cache_manifest_sha256") != cache.manifest_sha256
        or index.get("score_file_sha256") != cache.manifest["outputs_sha256"]["d9_smoothed_generic_f64.bin"]
        or index.get("row_count") != len(cache.scores)
        or index.get("fold") != cache.manifest["fold"]
        or type(n) is not int or not (1 <= n <= len(cache.scores) + 1)):
        raise ValueError("Candidate index not bound to verified frozen cache")
    p = Path(work_dir) / CANDIDATES
    if (not p.is_file() or p.stat().st_size != n * 8
        or sha256(p) != index.get("candidate_sha256")):
        raise ValueError("Candidate file SHA256 or length mismatch")
    c = np.memmap(p, mode="r", dtype="<f8", shape=(n,))
    if float(c[0]) != 0.0:
        raise ValueError("Candidate file must begin at 0")
    # Chunked ascending validation avoids constructing a 33M-element diff.
    for a in range(0, n, 1_000_000):
        b = min(n, a + 1_000_000)
        block = c[a:b]
        if (not np.isfinite(block).all() or np.any(block < 0) or np.any(block > 1)
            or (b - a > 1 and np.any(np.diff(block) <= 0))
            or (a > 0 and not float(block[0]) > float(c[a - 1]))):
            raise ValueError("Non-increasing or out-of-range cutoff candidate file")
    return c, index


def _verify_python(cache: VerifiedCache, cutoff: float, expected: int, cap: int):
    count = 0
    for j in range(len(cache.offsets) - 1):
        a, b = int(cache.offsets[j]), int(cache.offsets[j + 1])
        count += len(alarms_from_smoothed(cache.starts[a:b], cache.scores[a:b], cutoff))
        if count > cap:
            raise AssertionError("Independent A6 scorer rejected selected cutoff")
    if count != expected:
        raise AssertionError(f"Independent A6 mismatch: {count} != {expected}")


def _initial_target(cache, candidates, target, hours):
    cap = floor(target * hours / 24 + 1e-12)
    first = float(_island_floor(cache.starts, cache.scores, cache.offsets, cap))
    rank = int(np.searchsorted(candidates, first, side="left"))
    if rank >= len(candidates):
        raise RuntimeError("No feasible cutoff <=1; >1 sentinel requires team review")
    return {"target": target, "cap": cap, "first_rank": rank,
            "stack": [[rank, len(candidates) - 1]],
            "exact_cache": {}, "bound_calls": 0, "exact_calls": 0,
            "ranks_pruned": 0, "nodes_processed": 0,
            "selected_rank": None, "selected_cutoff": None,
            "selected_alarms": None, "status": "SEARCHING_NOT_CALIBRATED"}


def _state_identity(cache, index, hours, targets, team_hash_binding=None):
    if not isfinite(hours) or hours <= 0:
        raise ValueError("Externally audited positive calibration hours required")
    if tuple(targets) != TARGETS:
        raise ValueError("Complete frozen targets (1,2,5) required")
    return {"schema": SCHEMA, "cache_manifest_sha256": cache.manifest_sha256,
            "candidate_sha256": index["candidate_sha256"],
            "source_sha256": sha256(Path(__file__)),
            "fold": cache.manifest["fold"], "hours_hex": float(hours).hex(),
            "targets": list(targets),
            "search_strategy": "DEFERRED_EXACT_split_if_width_gt_32_v1",
            "scientific_dependency_sha256": {
                filename: sha256(Path(__import__('importlib').util.find_spec(filename[:-3]).origin))
                for filename in (
                    "a7_nonzero_certified_review.py", "threshold_calibration.py",
                    "event_scorer.py", "alarm_postprocessing.py")},
            "team_hash_binding": team_hash_binding}


def _state_seal(state: dict) -> str:
    body = {k: v for k, v in state.items() if k != "checkpoint_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def _save_state(path: Path, state: dict):
    state["checkpoint_sha256"] = _state_seal(state)
    atomic_json(path, state)


def _load_state(path: Path):
    state = json.loads(path.read_text())
    if state.get("checkpoint_sha256") != _state_seal(state):
        raise ValueError("Search checkpoint integrity checksum mismatch")
    return state


def _start_state(cache, index, hours, targets, team_hash_binding=None):
    return {"identity": _state_identity(cache, index, hours, targets, team_hash_binding),
            "status": "INCOMPLETE_NOT_CALIBRATED",
            "target_states": {}, "all_targets_final": False}


def advance_search(cache: VerifiedCache, candidates: np.ndarray, index: dict,
                   work_dir: Path, *, calibration_hours: float,
                   targets: Sequence[int] = TARGETS,
                   max_steps: int = 30,
                   max_bound_checks_per_target: int = 25_000,
                   max_exact_checks_per_target: int = 2_500,
                   max_rss_mib: int = 2_500,
                   resume: bool = False,
                   team_hash_binding: dict | None = None):
    """Run <=max_steps certificate nodes, persist intermediate search state.

    Strictly NO candidate release until all three targets are independently
    verified. Checkpoints don't contain valid partial study results.
    """
    if _range_lower_bound_fast is None or _count_exact_fast is None or njit is None:
        raise RuntimeError("Numba exact engine and certified range bound required")
    if (max_steps < 1 or max_steps > 1_000 or max_bound_checks_per_target < 1
        or max_exact_checks_per_target < 1 or max_rss_mib < 256):
        raise ValueError("Invalid safety budgets")
    work_dir = Path(work_dir)
    statepath = work_dir / STATE
    if team_hash_binding is not None and index.get("team_hash_binding") != team_hash_binding:
        raise ValueError("Team SHA-256 binding mismatch in candidate index")
    identity = _state_identity(cache, index, calibration_hours, targets, team_hash_binding)
    if statepath.exists():
        if not resume:
            raise FileExistsError("Checkpoint exists: use explicit --resume")
        state = _load_state(statepath)
        if state.get("identity") != identity:
            raise ValueError("Resume identity mismatch: frozen inputs, code or parameters changed")
    else:
        if resume:
            raise FileNotFoundError("No checkpoint exists to resume")
        state = _start_state(cache, index, calibration_hours, targets, team_hash_binding)
        _save_state(statepath, state)
    if state.get("status") == "ALL_TARGETS_VERIFIED_REVIEW_ONLY":
        csvpath = work_dir / FINAL_CSV
        manifestpath = work_dir / FINAL_MANIFEST
        if csvpath.exists() and manifestpath.exists():
            out_manifest = json.loads(manifestpath.read_text())
            if (out_manifest.get("results_csv_sha256") != sha256(csvpath)
                or out_manifest.get("candidate_sha256") != index["candidate_sha256"]
                or out_manifest.get("search_state_sha256") != sha256(statepath)
                or out_manifest.get("team_hash_binding") != team_hash_binding):
                raise ValueError("Existing review handoff hashes changed")
        elif not csvpath.exists() and not manifestpath.exists():
            _release_review_only(cache, index, work_dir, calibration_hours, state)
        else:
            raise ValueError("Partially published handoff; manual audit required")
        return state
    if state.get("status") != "INCOMPLETE_NOT_CALIBRATED":
        raise ValueError("Invalid checkpoint status")
    nsteps = 0
    for target in targets:
        key = str(target)
        if key not in state["target_states"]:
            state["target_states"][key] = _initial_target(cache, candidates, target, calibration_hours)
            _save_state(statepath, state)
        t = state["target_states"][key]
        if t["status"] == "VERIFIED_INTERNAL_NOT_RELEASED":
            continue
        if t["status"] != "SEARCHING_NOT_CALIBRATED":
            raise ValueError("Checkpoint target state corrupt")
        cap = int(t["cap"])
        if cap == 0:
            max_sc = float(np.max(cache.scores))
            cutoff = float(np.nextafter(max_sc, np.inf))
            rank = int(np.searchsorted(candidates, cutoff, side="left"))
            if rank == len(candidates) or float(candidates[rank]) != cutoff:
                raise RuntimeError("Zero-cap feasible threshold unavailable within [0,1]")
            if int(_count_exact_fast(cache.starts, cache.scores, cache.offsets, max_sc, 0)) < 1:
                raise AssertionError("Zero-cap boundary minimality check failed")
            _verify_python(cache, cutoff, 0, cap)
            t.update({"selected_rank": rank, "selected_cutoff": cutoff,
                      "selected_alarms": 0, "status": "VERIFIED_INTERNAL_NOT_RELEASED",
                      "stack": []})
            _save_state(statepath, state)
            continue
        while t["stack"] and nsteps < max_steps:
            if resident_bytes() > max_rss_mib * 1024**2:
                _save_state(statepath, state)
                raise MemoryError("Sampled RSS guard exceeded; checkpoint retained")
            if t["bound_calls"] >= max_bound_checks_per_target:
                _save_state(statepath, state)
                raise RuntimeError("Total certificate budget exhausted; NO cutoff released")
            lo, hi = map(int, t["stack"][-1])
            bound = int(_range_lower_bound_fast(cache.starts, cache.scores, cache.offsets,
                                                 float(candidates[lo]), float(candidates[hi]), cap))
            # The node is removed only after a successful bound call.
            t["stack"].pop()
            t["bound_calls"] += 1
            t["nodes_processed"] += 1
            if bound > cap:
                t["ranks_pruned"] += hi - lo + 1
            elif hi - lo + 1 > 32:
                # Versioned deferred-exact order: split a wide *inconclusive*
                # interval before spending an exact A6 call at its lowest rank.
                # DFS stack is LIFO, so right is pushed before left.
                mid = lo + (hi - lo) // 2
                t["stack"].append([mid + 1, hi])
                t["stack"].append([lo, mid])
            else:
                cached = t["exact_cache"].get(str(lo))
                if cached is None:
                    if t["exact_calls"] >= max_exact_checks_per_target:
                        # Restore node and persist a resumable (not released) state.
                        t["stack"].append([lo, hi])
                        t["bound_calls"] -= 1
                        t["nodes_processed"] -= 1
                        _save_state(statepath, state)
                        raise RuntimeError("Total exact-count budget exhausted; NO cutoff released")
                    cached = int(_count_exact_fast(cache.starts, cache.scores, cache.offsets,
                                                   float(candidates[lo]), cap))
                    t["exact_cache"][str(lo)] = cached
                    t["exact_calls"] += 1
                if cached <= cap:
                    # Independent A6 recount before this target is marked complete.
                    _verify_python(cache, float(candidates[lo]), cached, cap)
                    t.update({"selected_rank": lo,
                              "selected_cutoff": float(candidates[lo]),
                              "selected_alarms": cached,
                              "status": "VERIFIED_INTERNAL_NOT_RELEASED", "stack": []})
                elif lo < hi:
                    mid = lo + (hi - lo) // 2
                    t["stack"].append([mid + 1, hi])
                    if lo + 1 <= mid:
                        t["stack"].append([lo + 1, mid])
            nsteps += 1
            # One atomic checkpoint per processed tree node; safe on interruption.
            _save_state(statepath, state)
            if t["status"] == "VERIFIED_INTERNAL_NOT_RELEASED":
                break
        if t["status"] != "VERIFIED_INTERNAL_NOT_RELEASED":
            if not t["stack"]:
                raise RuntimeError("No feasible cutoff <=1; no candidate artifact written")
            break
        if nsteps >= max_steps:
            break
    if all(state["target_states"].get(str(x), {}).get("status") ==
           "VERIFIED_INTERNAL_NOT_RELEASED" for x in targets):
        state["status"] = "ALL_TARGETS_VERIFIED_REVIEW_ONLY"
        state["all_targets_final"] = True
        _save_state(statepath, state)
        _release_review_only(cache, index, work_dir, calibration_hours, state)
    return state


def _release_review_only(cache, index, work_dir, hours, state):
    """Only full set of independently checked targets gets a review CSV."""
    if state["status"] != "ALL_TARGETS_VERIFIED_REVIEW_ONLY" or not state["all_targets_final"]:
        raise ValueError("Cannot release incomplete checkpoint")
    csvpath = work_dir / FINAL_CSV
    manifestpath = work_dir / FINAL_MANIFEST
    if csvpath.exists() or manifestpath.exists():
        raise FileExistsError("Review outputs already exist; never overwrite")
    rows = []
    for target in TARGETS:
        t = state["target_states"][str(target)]
        if t["status"] != "VERIFIED_INTERNAL_NOT_RELEASED":
            raise AssertionError("Incomplete target in release")
        count = int(t["selected_alarms"])
        rows.append({"outer_fold": cache.manifest["fold"],
                     "target_fa_per_24h": target,
                     "cutoff": repr(t["selected_cutoff"]),
                     "calibration_alarms": count,
                     "observed_fa_per_24h": repr(24.0 * count / hours),
                     "calibration_hours": repr(hours),
                     "candidate_rank": t["selected_rank"],
                     "review_status": "CANDIDATE_NOT_APPROVED"})
    tmp = csvpath.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, csvpath)
    atomic_json(manifestpath, {
        "schema": SCHEMA, "status": "REVIEW_ONLY_NOT_APPROVED",
        "fold": cache.manifest["fold"],
        "cache_manifest_sha256": cache.manifest_sha256,
        "candidate_sha256": index["candidate_sha256"],
        "search_state_sha256": sha256(work_dir / STATE),
        "results_csv_sha256": sha256(csvpath),
        "frozen_targets": list(TARGETS),
        "audited_calibration_hours": hours,
        "protected_Tk_accessed": False,
        "training_only": True,
        "team_hash_binding": state["identity"].get("team_hash_binding"),
        "team_approval_required_before_use": True,
    })
