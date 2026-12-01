# Protocol amendment v1.4: official SeizeIT2 split robustness check (exploratory)

**Amends:** `prereg.md` v1.0 and amendments v1.1, v1.2-CS, v1.3. None is edited.
**Frozen:** 2026-11-30, git tag `prereg-v1.4`, before any score from this analysis exists.
**Status:** EXPLORATORY, outcome-informed (requested by the mentor after reviewing the v1.1 results).
Estimates only; no p-values. Does not change the confirmatory result.

## O1. Question
Does the k = 3 personalization result hold when the generic model is trained on the dataset authors' published
split instead of our five folds?

## O2. Split
Bhagubai et al. (2025), Technical Validation: "The training set corresponds to the data from patients sub-001
to sub-096 and the validation set from patients sub-097 to sub-125." The same IDs are listed in
`net/datasets/SZ2_validation.tsv` and `SZ2_test.tsv` of the authors' repository (github.com/mbhagubai/seizeit2).

## O3. Design
- **Generic model:** one LightGBM model trained on the fixed 10:1 background subsample of all 96 training
  patients (sub-001 to sub-096), fixed `LGB_PARAMS`, class-balanced weights, montage feature on, per-patient
  rule A8 (other patients' full recordings). No held-out patient (sub-097 to sub-125) enters generic training.
- **Scored patients:** primary patients (eligible at k = 3, gap 6 h) in sub-097 to sub-125 (expected 11).
  Personalization seizures always precede the test period (unchanged v1.0 period rules, `splits_exact/
  periods_k.csv`), so every scored patient is evaluated only on seizures after personalization.
- **Variants:** generic, personalized (k = 3, w = 1), background-only. Other-patient is not run.
- Everything else as in the v1.1 primary run (native T_3 windows, masking, overlap rule `earliest`).

## O4. Outputs
Mean per-patient AUROC gain vs generic and own-seizure contrast vs background-only, patient bootstrap 95% CI
(10,000 resamples, seed 0), number improved, and generic AUROC. Reported next to the v1.1 results for the
same patients (five-fold generic). With about 11 patients, intervals will be wide; the result is described
as a robustness check, not a separate estimate of the effect.

**Code.** `code/official_split.py` (imports `personalize.py` unchanged).

## Deviations-log row (appended to `prereg.md` §13)
| 2026-11-30 | Reviewer-requested robustness check: generic model trained on the official SeizeIT2 training split (sub-001 to sub-096); k = 3 personalized and background-only scored on primary patients in sub-097 to sub-125; estimates only | Check that the result does not depend on our fold assignment | **Exploratory, outcome-informed**; amendment v1.4, tag `prereg-v1.4` |
