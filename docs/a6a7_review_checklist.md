# Candidate A6/A7 implementation — review checklist (NOT APPROVED)

**Purpose:** Extend *merged* PR #9 `src/alarm_postprocessing.py` to implement the frozen
`prereg-v1.1` / `docs/event_scorer_spec.md` v4 event pipeline. The new modules
should be shared by every model/variant, not treated as a substitute or
parallel alternative to an approved scorer.

## What is implemented

- A6 (per-run) trailing 30-window causal smoothing: explicitly **imported from merged D9**.
  QC-invalid/missing windows force a temporal reset. An episode starts at the
  first positive window's **centre** and ends at the last window's **end**.
- D9 300 s refractory measured from the end of the last accepted episode;
  suppressed episodes do not extend it.
- A6 merge for alarm gaps strictly less than 90 s; split episodes longer than
  300 s, *after* refractory.
- A6 SzCORE-like overlap with 30 s early / 60 s late tolerance, many-to-many,
  D11 straddling-tail neutralization, and D2b fully-dropped seizure counts.
- False alarms / 24 h of provided **recorded** test hours; usable-hour metric
  secondary. These hours **cannot be inferred** from overlapping scored windows.
- A7 calibration for targets 1, 2, 5 FA/day, selecting the earliest feasible
  score-induced threshold **without assuming monotone FA counts**.
- Unit tests include all frozen T1–T16 case expectations and additional
  no-warmup/QC/refractory/recording-hours cases.

## Essential review / missing external inputs

1. **Confirm actual merged D9 interface.** This bundle **does not replace**
   `src/alarm_postprocessing.py`. Test on the current default branch after PR #9.
2. **Cross-check with EPFL `timescoring`** on T1–T16 where rules coincide; no
   independent reference comparison has yet been performed.
3. **Approve floating cutoff convention:** cutoff candidates include 0 and the
   smallest representable floating value above each distinct smoothed score
   (and if necessary a value above the maximum probability). This makes “lowest
   cutoff” precise and exhaustive. Confirm whether a cutoff >1 is allowed when
   zero alarms is necessary; document as an implementation detail, not a
   protocol amendment.
4. **Validate A7 denominator:** each calibration run's eligible *recorded*
   background hours from P_k, with seizures/masked/QC windows handled as
   specified. Reconstructing these hours from the 2-second overlapping windows
   will be incorrect.
5. **Generate separate generic probabilities on valid P_k background** from
   the frozen per-fold model; do not use held-out T_k predictions for cutoff
   selection. For generic baseline, use training-fold background, not P_k.
6. **Precompute D2b status** from the QC log/valid windows, and flag seizures
   straddling each test start from exact run annotations. Do not assume that a
   missing label == fully dropped seizure.
7. **Record run-level test durations** including partial first/last runs from
   frozen `periods_k.csv` and `recordings_exact.csv`. Keep each run separate.
8. **Require protocol/team review and protected evaluation authorization** before
   scoring the 43 protected patients. No real test data are scored in this bundle.
9. **Check performance at actual P_k sizes.** The exact A7 cutoff search may
   be computationally expensive: postprocessing counts are nonmonotone, so
   a binary search or unapproved heuristic grid is not substituted.
10. **Record provenance:** v1.1 tag + commit, exact inputs + hashes, model
    fold, cutoffs and denominators, D9 commit and timescoring comparison.

## How to integrate on your Mac

```bash
conda activate tf312
cd ~/PyCharmMiscProject/bte-epilepsy-research
git fetch origin
# Create an isolated branch from the latest default branch after PR 9 merged.
branch=$(gh api repos/Nikash-Naik/bte-epilepsy-research --jq .default_branch)
git switch -c edward/a6a7-implementation "origin/$branch"
# FIRST check 'git status' and avoid switching if you have uncommitted work;
# alternatively use an isolated git worktree.

# Copy four files from this ZIP, leaving the merged D9 module untouched.
python -m pytest -q tests/test_alarm_postprocessing.py \
  tests/test_event_scorer.py tests/test_threshold_calibration.py
```

**Important:** This is a code-and-unit-test milestone, not completion of the
Week 3 threshold-only **real** evaluation. Actual P_k export, approved scorer,
leak checks, protected authorization, and event outputs remain necessary.
