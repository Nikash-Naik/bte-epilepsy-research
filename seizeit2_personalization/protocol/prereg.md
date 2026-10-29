# Protocol: time-ordered personalization curves for behind-the-ear EEG (SeizeIT2)

**Status: DRAFT v0.2, NOT FROZEN.** Drafted 2026-10-24.
**Primary analysis (43 patients at k=3): not run. No primary-cohort test period has been scored.**
**Freeze date / git tag / external timestamp:** [TBD, filled in at freeze; see "Freeze procedure" at the end]

How to read this file:
- `[TBD]` = cannot be fixed until an outside answer arrives (Tanishq, the SeizeIT2 authors, `people_left.csv`).
- `[DECISION]` = the proposal left this open. A default is proposed here. The team must confirm it before the freeze.
- Everything else is copied from the PI-approved proposal, or from `pilot.json` where noted.
- After the freeze, any change is labelled **exploratory** in every table and figure, and recorded in the Deviations log.

---

## 1. Question and hypotheses

**Question.** For a person with focal epilepsy wearing a behind-the-ear EEG device, how much does a detector improve on that person's later seizures when it is retrained on their first k recorded seizures, and does the gain depend on the patient's own seizures?

**H1.** The mean per-patient window-level AUROC gain (personalized at k=3 minus generic, feature model) is not zero.
**H0.** The mean gain is zero.

This is the only confirmatory hypothesis. Everything else in this protocol is an estimate with a 95% confidence interval (Section 9).

## 2. Data

- **Dataset:** SeizeIT2, OpenNeuro ds005873. 125 patients, 2-channel behind-the-ear EEG, 256 Hz, 5 European monitoring units.
- **Fields used:** `eventType`, onset, duration, `recordingDuration`, run number, `EEGMontage`.
- **Seizure count:** the proposal says 883, the data paper says 886. **[TBD: Tanishq to state which files he counted. The count used is recorded in `people_left.csv` and is not a protocol parameter.]**
- **Licence:** CC0 in `dataset_description.json` vs CC BY-NC-ND 4.0 in the paper. **[TBD: authors to confirm.]** Until confirmed, the repository holds code, protocol and split lists only: no EEG, no derived features, no scores.
- **Chronology:** run order is assumed to be time order. **[TBD: authors to confirm that runs are chronological and non-overlapping within a patient.]** If this is refuted, "later" is restated as "later in run order" or the study is stopped (Section 11).
- **Access history:** see `logs/access_log.md`. That log is part of this protocol.

## 3. Time and period definitions

Everything is computed per patient, after sorting that patient's recordings by run number.

- **Recorded time** = cumulative sum of `recordingDuration` over runs in run order. It is not clock time.
- **Seizure k** = the k-th seizure in run order, by onset within run.
- **Personalization period (P_k)** = every recording from the first up to and including the recording that contains seizure k.
- **Gap anchor (team-confirmed 2026-10-28):** The gap is measured in cumulative **recorded EEG hours** from the **end of the last seizure within P_k**, not necessarily seizure k and not the end of the P_k recording. P_k includes the entire run containing seizure k; any later seizures in that same run are masked for personalization but still determine the gap anchor. Unrecorded time between runs does not count toward the gap.
- **Test period (T_k; team-confirmed 2026-10-28):** Test begins at the exact recorded-time boundary `max(end of the run containing seizure k, end of the last seizure in P_k + gap_h)`. The boundary may fall **mid-run**; eligible windows begin at or after that boundary, subject to QC and other exclusions. Do not defer test start to the next complete recording. No personalization-period data may enter T_k.
- **Gap sensitivity:** the same rule with 12 h and 24 h.
- **Masked seizures:** seizures after seizure k that lie inside P_k, with a margin of 60 s on either side (Section 6).
- **Native test period (primary).** The T_k defined above for each k. For the primary endpoint, k=3.
- **Common test period (k-curve only).** For the 28 patients eligible at k=5, the T_5 windows are used as the test windows for k=1, 3 and 5. `periods_k.csv` stores both definitions in separate columns: `test_native_start/end` and `test_common_start/end`.

## 4. Eligibility

A patient is eligible at k if all of the following hold:
1. At least k+1 seizures.
2. **Montage consistency (team-confirmed 2026-10-28):** `EEGMontage` is treated as a three-category value: `left`, `right`, or `generalized`. `generalized` denotes the distinct BTEleft + BTEright two-lateral-channel montage described in the dataset README; it is neither interchangeable with `left`/`right` nor excluded as unknown. Every run in P_k **and every run contributing to T_k** must have the same montage value. Matching only the seizure-k run and a test-seizure run is insufficient.
3. At least one seizure in T_k.
4. No exclusion from the QC rules below removes all test seizures.

**Eligibility reference (team-confirmed from `people_left.csv`, 2026-10-28):** k=1 at 6 h: 72; k=3 at 6 h: 43; k=5 at 6 h: 28; k=3 at 12 h: 37; k=3 at 24 h: 27. Reproduce these counts with the finalized implementation and QC exclusions before freeze.

**QC exclusions.** Windows marked `impd`, and flat or saturated windows, are dropped and logged in `qc_log.csv`. A patient left with no test seizure after QC is dropped from the primary cohort. The reason is logged and the count reported.

**Pilot / primary separation.** The pilot used 29 patients (k=1). They must not be in the 43-patient primary cohort. `[TBD: overlap check. Run it before the freeze and record the result in `access_log.md`. If any pilot patient is in the 43, they stay in the cohort but this is reported, and the pilot-derived settings are labelled as having been informed by those patients.]` The proposal intended the pilot to use patients eligible at k=1 but not at k=3, plus never-eligible patients.

## 5. Splits

- All 125 patients are divided into **5 folds** (not only the 43 eligible).
- `[DECISION]` Assignment: stratify by (primary-eligible yes/no) and `EEGMontage` side, then assign within strata with a seeded shuffle, **seed 0**, round-robin across folds. There is no centre field in the data, so centre cannot be balanced. The assignment code and seed are in `code/make_folds.py`. `folds.csv` has columns `patient_id, fold`.
- A patient's generic model is trained on the other 4 folds only.
- Settings that need tuning are chosen by simulating personalization on training-fold patients only, never on the test patient (see Section 6; the weight rule below removes the main tuning loop).

## 6. Personalization rule (every variant is built this way)

Values marked **pilot** were chosen using only the 29 pilot patients (`protocol/pilot/pilot.json`, `primary_patients_evaluated: false`).

| Parameter | Fixed rule |
|---|---|
| Windows | 2 s, 1 s overlap; 0.5–40 Hz band-pass; 50 Hz notch; drop `impd`, flat, saturated |
| Generic training data | All seizure windows of training-fold patients plus a fixed random subsample of their non-seizure windows: **10 per seizure window (pilot)**, seed 0, drawn once and reused; class weights balance the classes |
| Patient data added | All P_k windows (background up to the end of the recording holding seizure k) plus the windows of exactly the first k seizures |
| Masked windows | Seizures after the k-th inside P_k, plus **60 s either side (pilot)**; `impd`, flat and saturated windows. Masked windows are removed from all training sets |
| Patient weight w | **w = 1 (pilot).** Replaces the proposal's grid {1, 5, 10, 20}. The pilot mean gain fell as w rose (+0.0167 at w=1, +0.0041 at w=5, −0.0014 at w=10, −0.0093 at w=20) and the SD rose. Fixing w=1 removes the need to tune w on simulated patients |
| Balance within patient data | Class weights balance the patient's seizure and background windows |
| Per-seizure weighting | Each of the k seizures carries equal total weight, whatever its length |
| Background-only | The same patient background windows and w; seizure windows removed |
| Other-patient seizures | Test patient's own background + the first k seizures of a donor, rescaled to the same total seizure weight; 2 donor assignments (seeds 0 and 1), averaged per patient |
| Donor choice | `[DECISION]` For each (test patient, seed s, k), draw uniformly from patients that are in a different fold, have the same `EEGMontage`, and have at least k seizures, using an RNG seeded by (s, patient_id, k). The assignments are written to `splits/donors.csv` before any scoring |
| Strongest model personalization | Foundation model: retrain the probe only. EEGNet: last layer only. Learning rate and epochs chosen by simulated personalization on training-fold patients only; no early stopping on test data |
| Test period | Never used for training, tuning, weights or cut-offs |

The pilot's k=1 gain and SD informed these settings. The pilot did not test k=3, so the settings are assumed, not shown, to carry over to k=3.

## 7. Models

- **Primary (feature model):** LightGBM on window features: log band power (delta, theta, alpha, beta), line length, variance, spectral entropy, cross-channel correlation.
- **Secondary (strongest model):** a frozen EEG foundation model with a linear probe, or EEGNet (braindecode). The day-3 smoke test picks one: the foundation model if it accepts 2 channels and probe AUROC is at least 0.70, otherwise EEGNet. The secondary model never replaces the primary.
- **Not run:** ChronoNet.
- **Variants, for each model:** generic; personalized k = 1, 3, 5; background-only; other-patient seizures (2 donors); threshold-only (event metrics only).

## 8. Primary endpoint

**The mean per-patient window-level AUROC gain at k=3, personalized minus generic, from the feature model, on the native test period T_3 (gap ≥ 6 recorded hours).**

- One value per patient: AUROC of the personalized model on that patient's T_3 windows minus AUROC of the generic model on the same windows.
- A patient with a T_3 that has no seizure window or no non-seizure window is not eligible (so AUROC is always defined).
- Window-level AUROC is computed within a patient only; windows are never pooled across patients.

## 9. Statistics

- **Primary test:** two-sided paired t-test on the per-patient gains, alpha 0.05, n = [TBD, expected 43]. Reported with the mean gain and a 95% patient-level bootstrap CI (patients resampled, 10,000 resamples, percentile interval, seed 0).
- **One confirmatory test.** No multiplicity correction is needed.
- **Everything else is an estimate with a 95% bootstrap CI, not a test:** k-curves (all eligible, and the same 28 patients on the common test period), background-only and other-patient controls, gap sensitivity (12 h, 24 h), event metrics, the strongest model, subgroup breakdowns, and the optional CHB-MIT check.
- **Event metrics:** any-overlap matching. Generic cut-off set on training patients; personalized cut-off set on the patient's P_k. Threshold-only variant keeps the generic scores and changes only the cut-off.
- **Not used:** equivalence tests, DeLong tests, mixed models on windows.
- **Sample size.** dz = 0.44 detectable at n = 43 (two-sided, alpha 0.05, power 0.80). With the pilot SD of the gain (0.077953, k=1, 29 patients) the detectable gain is **0.0343 AUROC**. The pilot mean gain was **+0.0167**, about half that. If the k=3 gain resembles the pilot's k=1 gain, this study has well under 80% power. A non-significant result with a wide interval is reported as inconclusive and is not read as "no effect". The pilot SD is from k=1; the primary endpoint is k=3, so the SD may differ.
- **Sex and seizure-type breakdowns:** effect sizes with CIs only. Sex counts: [TBD].

## 10. Leak checks (`code/leak_checks.py`, must pass before any primary score is computed)

Required by the proposal:
1. The test patient is never in their own generic model's training folds.
2. No test-period window appears in any training set, tuning set, or cut-off calculation.
3. Every donor is from a different fold from the test patient, has the same electrode side, and has at least k seizures.
4. For every patient and k: P_k ends before the gap starts, the gap is at least 6 (12, 24) recorded hours, T_k starts after the gap, and the three periods do not overlap.

Added in this draft (the team should accept or strike before the freeze):

5. Any tuning loop (learning rate and epochs for the strongest model) uses only training-fold patients, and never the patient it will later be applied to.
6. No masked seizure window, 60 s margin, `impd`, flat or saturated window appears in any training set.
7. The primary cohort and the pilot patients are disjoint, or the overlap is listed.
8. `donors.csv`, `folds.csv` and `periods_k.csv` are unchanged since the freeze (compare SHA-256 hashes).

## 11. Stopping and narrowing rules (fixed now)

- **Generic headroom (from the pilot):** median generic AUROC ≥ 0.97 or < 0.60 means stop or debug. `[TBD: the pilot file does not report generic AUROC. Confirm with the pilot runner that this was checked.]`
- **Run order refuted by the authors:** "later" is replaced by "later in run order", or the study is stopped.
- **Personalization already published or in press (confirmed by the authors):** switch to the backup project.
- **Primary result:** reported whatever its sign or size.

## 12. Limitations carried over (copy into the paper)

- Recording chronology unconfirmed (run order assumed).
- Raw EEG quality control was incomplete when the pilot ran.
- The pilot and primary cohorts may overlap (unchecked at drafting).
- The pilot settings were compared on exploratory data.
- The pilot SD is from k=1; the primary endpoint is k=3.
- The pilot mean gain (+0.0167) is about half the detectable gain (0.0343).
- Five centres, one device, 2 channels; no age or centre fields. Claims are limited to gains within a monitoring stay.

## 13. Deviations log (append after freeze; label every entry exploratory)

| Date | What changed | Why | Label |
|---|---|---|---|
| | | | |

## 14. Freeze procedure

Do not freeze until all of these are done:
- [ ] Authors answered: chronology, prior or in-press personalization, licence.
- [ ] Tanishq answered: seizure count, sex counts. `people_left.csv` delivered and recomputed under the gap anchor in Section 3.
- [ ] Pilot / primary overlap checked and logged.
- [ ] Every `[DECISION]` confirmed by the team (and the mentor or PIs).
- [ ] `folds.csv`, `periods_k.csv`, `donors.csv` generated and the leak checks pass.
- [ ] No primary-cohort test period has been scored. `access_log.md` agrees.

Then:
1. Fill the status line at the top, remove `DRAFT`, commit.
2. Compute `sha256sum` (PowerShell: `Get-FileHash protocol\prereg.md -Algorithm SHA256`) of `prereg.md`, `folds.csv`, `periods_k.csv` and `donors.csv`.
3. **Externally timestamp before scoring:** push to the team repo, and email the hashes to the mentor (or post to OSF). Record the location and time in `access_log.md`.
4. `git tag -a prereg-v1 -m "Frozen YYYY-MM-DD"` then `git push --tags`.
5. A local tag alone is not an external timestamp. Do not score a primary patient before step 3 is done.
