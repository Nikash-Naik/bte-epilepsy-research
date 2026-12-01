# Protocol amendment v1.3: reviewer-requested robustness analyses (exploratory)

**Amends:** `prereg.md` v1.0, `prereg_amendment_v1.1.md` (tag `prereg-v1.1`) and `prereg_amendment_v1.2-CS.md`
(tag `prereg-v1.2-cs`). None is edited.
**Frozen:** 2026-11-30, git tag `prereg-v1.3`, before any score from these analyses exists.
**Status:** EXPLORATORY and outcome-informed. Requested by the mentor (Kiran) after reviewing the v1.1 results.
Nothing here changes the confirmatory analysis or its result. No p-values.

## R1. k-curve with matched background (owner: Sindhya)

**Question.** In the same-28 k-curve (k = 1, 3, 5 scored on the common k = 5 test windows), a larger k also
brings more of the patient's background EEG into personalization, because the personalization period P_k
grows with k. Does the gain still rise with k when background exposure is held fixed?

**Design.** Identical to the v1.1 same-patient k-curve (28 patients eligible at k = 5, gap 6 h, native T_5 test
windows, LightGBM, fixed `LGB_PARAMS`, w = 1, montage feature on, per-patient rule A8, overlap rule
`earliest`, same generic model per outer fold) except:

- **Background:** for every k, the patient's personalization background is the background of P_1 (the
  recordings up to and including the one holding the first seizure), with the v1.0 masking rule applied at
  k = 1 (seizures after the first, plus 60 s margins, removed). P_1 is contained in P_3 and P_5, so the same
  background windows are used at k = 1, 3 and 5.
- **Seizures:** the windows of the first k seizures, exactly as in v1.1 (`patient_data` at k).
- **Weights:** unchanged rule (background half w/2 spread over the background windows; seizure half w/2 split
  equally across the k seizures).
- **Variants:** generic, personalized (k = 1, 3, 5), background-only (one fit per patient, since its
  background is the same at every k). Other-patient is not run.

**Built-in check.** At k = 1 the matched design is identical to the v1.1 same-k1 run, so its per-patient
personalized and background-only AUROCs must equal `results_v1.1/estimates_same_k1_per_patient.csv`. Any
difference is reported and the analysis is not interpreted until it is explained.

**Outputs (estimates only).** Per k: mean per-patient AUROC gain vs generic and vs background-only, patient
bootstrap 95% CI (10,000 resamples, seed 0), number improved, median. Reported next to the v1.1 same-28
curve. Interpretation: if the gain still rises with k, more seizures help with background held fixed; if the
rise shrinks or disappears, part of the v1.1 k-curve reflected additional background.

**Code.** `code/kcurve_matched_bg.py` (imports `personalize.py` unchanged).

## R2. CBraMod beyond a frozen linear probe (owner: Nikash)

**Question.** Is the null CBraMod personalization result specific to a frozen encoder with a linear probe?

**Design.** Same 43 primary patients, k = 3, gap 6 h, same windows, folds, donors and controls as the v1.1
CBraMod run, with two adaptation variants:

- **R2a Patient-specific normalization:** each patient's embeddings are standardized with the mean and SD of
  that patient's own P_3 background embeddings (no seizure labels, no test data); the generic probe is
  applied to standardized embeddings, and personalization updates the probe as in v1.1.
- **R2b Partial fine-tuning:** the last transformer block of CBraMod plus the probe are updated during
  personalization. Learning rate and epochs are chosen by the same nested rehearsal on training-fold
  patients as v1.1 (grid fixed in Nikash's run configuration, committed before the run).

Variants: generic, personalized, background-only, other-patient (both donor seeds), for each of R2a and R2b.
Outputs: as in v1.1 A5 (mean gain with patient-bootstrap CIs, own-seizure contrasts), estimates only. If R2
cannot be completed before submission, the paper states that only a frozen encoder with a linear probe was
evaluated.

## Gates
- [x] This file and `code/kcurve_matched_bg.py` committed; tag `prereg-v1.3` pushed before any R1 score.
- [ ] R2 configuration (grid, layers unfrozen) committed by Nikash before his run.
- [x] Access-log row added.

## Deviations-log row (appended to `prereg.md` §13)
| 2026-11-30 | Reviewer-requested robustness analyses: R1 same-28 k-curve with background fixed at P_1 for k = 1, 3, 5; R2 CBraMod with patient-specific embedding normalization and partial fine-tuning; estimates only | Separate seizure count from background exposure; test whether the CBraMod null depends on the frozen-probe choice | **Exploratory, outcome-informed** (requested after `results-v1.1`); amendment v1.3, tag `prereg-v1.3` |
