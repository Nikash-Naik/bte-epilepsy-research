# Protocol: time-ordered personalization curves for behind-the-ear EEG (SeizeIT2)

**Status: FROZEN v1.0 — protocol frozen before primary scoring.**
**Freeze date:** 2026-11-02 (record actual commit/tag and external timestamp below).
**Primary analysis (43 patients at k=3): not run as of freeze.**
**Implementation validation:** IN PROGRESS; outstanding audits are mandatory pre-scoring gates (Section 10).

How to read this file:
- This version freezes the decisions currently agreed by the team; it does not certify that implementation audits are complete.
- Remaining validation items are explicitly listed as pre-scoring gates in Sections 10 and 14.
- After the freeze, any change to the analysis design is recorded in the Deviations log. Outcome-informed changes/analyses are designated exploratory.

---

## 1. Question and hypotheses

**Question.** For a person with focal epilepsy wearing a behind-the-ear EEG device, how much does a detector improve on that person's later seizures when it is retrained on their first k recorded seizures, and does the gain depend on the patient's own seizures?

**H1.** The mean per-patient window-level AUROC gain (personalized at k=3 minus generic, feature model) is not zero.
**H0.** The mean gain is zero.

This is the only confirmatory hypothesis. Everything else in this protocol is an estimate with a 95% confidence interval (Section 9).

## 2. Data

- **Dataset:** SeizeIT2, OpenNeuro ds005873. 125 patients, 2-channel behind-the-ear EEG, 256 Hz, 5 European monitoring units.
- **Fields used:** `eventType`, onset, duration, `recordingDuration`, run number, `EEGMontage`. The supplied `seizures.csv` has 883 rows; `run_durations.csv` has 2,850 runs for 125 patients. Recording durations are the unrounded `RecordingDuration` values from `_eeg.json` (whole seconds), not the rounded `run_timeline.csv` values.
- **Seizure count:** the proposal says 883, the data paper says 886. The delivered `seizures.csv` contains **883** annotations across 125 patients, extracted by selecting `eventType` beginning with `sz`. The paper reports 886; the discrepancy remains open and is not an eligibility parameter.
- **Licence:** CC0 in `dataset_description.json` vs CC BY-NC-ND 4.0 in the paper. **[TBD: authors to confirm.]** Until confirmed, the repository holds code, protocol and split lists only: no EEG, no derived features, no scores.
- **Chronology:** the dataset authors confirmed that run numbers are chronological within patient; run numbers are not necessarily consecutive days. Runs are discontinuous, and physical overlap between runs remains unknown (the authors have not confirmed overlap). We therefore use chronological run order and cumulative recorded EEG time; unrecorded inter-run time is not represented.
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

**Eligibility reference (team-confirmed from `people_left.csv`, 2026-10-28):** k=1 at 6 h: 72; k=3 at 6 h: 43; k=5 at 6 h: 28; k=3 at 12 h: 37; k=3 at 24 h: 27. The generated `periods_k.csv` reproduces these counts, and the patient-level comparison with `people_left.csv` found **zero mismatches** for these five combinations. The script also reproduces the other four k/gap totals (k=1: 12h 64, 24h 50; k=5: 12h 27, 24h 19). This verifies annotation-based eligibility; final window-level QC and consumed-window leakage checks remain separate.

**QC exclusions.** Windows marked `impd`, and flat or saturated windows, are dropped and logged in `qc_log.csv`. A patient left with no test seizure after QC is dropped from the primary cohort. The reason is logged and the count reported.

**Pilot / primary separation.** Pilot Group B (29 patients; k=1 eligible but not k=3 at 6 h) is:
`sub-005, sub-008, sub-012, sub-014, sub-021, sub-024, sub-025, sub-028, sub-029, sub-040, sub-043, sub-044, sub-045, sub-062, sub-064, sub-065, sub-068, sub-075, sub-076, sub-085, sub-094, sub-100, sub-104, sub-107, sub-114, sub-118, sub-122, sub-123, sub-125`.
`pilot_groups.csv` also contains Group A (46 patients); `primary_43.csv` contains the primary IDs. Tanishq reports zero overlap among Group A, Group B, and primary 43. Record the actual list comparison and provenance in `access_log.md` before scoring.

## 5. Splits

- All 125 patients are divided into **5 folds** (not only the 43 eligible).
- Tanishq approved five folds, seed 0, and stratification. Implemented assignment: stratify by (primary-eligible yes/no) and `EEGMontage` side, then assign within strata with a seeded shuffle, **seed 0**, round-robin across folds. There is no centre field in the data, so centre cannot be balanced. The assignment code and seed are in `code/make_folds.py`. `folds.csv` has columns `patient_id, fold`.
- A patient's generic model is trained on the other 4 folds only.
- Settings that need tuning are chosen by simulating personalization on training-fold patients only, never on the test patient (see Section 6; the weight rule below removes the main tuning loop).

## 6. Personalization rule (every variant is built this way)

Values marked **pilot** were chosen using only the 29 pilot patients (`protocol/pilot/pilot.json`, `primary_patients_evaluated: false`).

| Parameter | Fixed rule |
|---|---|
| Windows | 2 s, 1 s overlap; 0.5–40 Hz band-pass; 50 Hz notch; drop `impd`, flat, saturated |
| Generic training data | All seizure windows of training-fold patients plus a fixed random subsample of their non-seizure windows: **10 per seizure window (pilot)**, sampled without replacement from each patient’s non-seizure windows after QC and edge-window removal, using `np.random.default_rng([0, patient_number])` where `patient_number` is the numeric portion of the `sub-XXX` identifier; drawn once and reused; class weights balance the classes. If fewer than 10:1 are available, retain all eligible background windows. Tanishq reports `sub-090` retained all 11,087 background windows (~6.6:1); `sub-090` is outside the primary 43. Reported totals across 125 patients: 50,512 seizure windows and 499,397 background windows. These totals have not been independently verified against feature files |
| Patient data added | All P_k windows (background up to the end of the recording holding seizure k) plus the windows of exactly the first k seizures |
| Masked windows | Seizures after the k-th inside P_k, plus **60 s either side (pilot)**; `impd`, flat and saturated windows. Masked windows are removed from all training sets |
| Patient weight w | **w = 1 (pilot).** Replaces the proposal's grid {1, 5, 10, 20}. The pilot mean gain fell as w rose (+0.0167 at w=1, +0.0041 at w=5, −0.0014 at w=10, −0.0093 at w=20) and the SD rose. Fixing w=1 removes the need to tune w on simulated patients |
| Balance within patient data | Class weights balance the patient's seizure and background windows |
| Per-seizure weighting | Each of the k seizures carries equal total weight, whatever its length |
| Background-only | The same patient background windows and w; seizure windows removed |
| Other-patient seizures | Test patient's own background + the first k seizures of a donor, rescaled to the same total seizure weight; 2 donor assignments (seeds 0 and 1), averaged per patient |
| Donor choice | Team approval required before freeze. Implemented rule: For each (test patient, seed s, k), draw uniformly from patients that are in a different fold, have the same `EEGMontage`, and have at least k seizures, using an RNG seeded by (s, patient_id, k). The assignments are written to `splits_exact/donors.csv` before any scoring |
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

- **Primary test:** two-sided paired t-test on the per-patient gains, alpha 0.05, planned eligible cohort n = 43 (subject to final QC/window availability). Reported with the mean gain and a 95% patient-level bootstrap CI (patients resampled, 10,000 resamples, percentile interval, seed 0).
- **One confirmatory test.** No multiplicity correction is needed.
- **Everything else is an estimate with a 95% bootstrap CI, not a test:** k-curves (all eligible, and the same 28 patients on the common test period), background-only and other-patient controls, gap sensitivity (12 h, 24 h), event metrics, the strongest model, subgroup breakdowns, and the optional CHB-MIT check.
- **Event metrics:** any-overlap matching. Generic cut-off set on training patients; personalized cut-off set on the patient's P_k. Threshold-only variant keeps the generic scores and changes only the cut-off.
- **Not used:** equivalence tests, DeLong tests, mixed models on windows.
- **Sample size.** dz = 0.44 detectable at n = 43 (two-sided, alpha 0.05, power 0.80). With the pilot SD of the gain (0.077953, k=1, 29 patients) the detectable gain is **0.0343 AUROC**. The pilot mean gain was **+0.0167**, about half that. If the k=3 gain resembles the pilot's k=1 gain, this study has well under 80% power. A non-significant result with a wide interval is reported as inconclusive and is not read as "no effect". The pilot SD is from k=1; the primary endpoint is k=3, so the SD may differ.
- **Sex and seizure-type breakdowns:** effect sizes with CIs only. Sex counts: pending confirmation; do not report subgroup counts until verified.

## 10. Leak checks (`code/leak_checks.py`, must pass before any primary score is computed)

Required by the proposal:
1. The test patient is never in their own generic model's training folds.
2. No test-period window appears in any training set, tuning set, or cut-off calculation.
3. Every donor is from a different fold from the test patient, has the same electrode side, and has at least k seizures.
4. For every patient and k: T_k starts at `max(end of seizure-k run, last seizure end within P_k + gap_h)` on cumulative recorded time, and P_k and T_k do not overlap. The seizure-based gap anchor may fall within P_k; therefore **do not** require the entire P_k recording to end before the gap clock starts.

Additional safeguards (team to accept or strike before freeze):

5. Any tuning loop (learning rate and epochs for the strongest model) uses only training-fold patients, and never the patient it will later be applied to.
6. No masked seizure window, 60 s margin, `impd`, flat or saturated window appears in any training set.
7. The primary cohort and the pilot patients are disjoint, or the overlap is listed.
8. `donors.csv`, `folds.csv` and `periods_k.csv` are unchanged since the freeze (compare SHA-256 hashes).

**Validation record (2026-11-02):** five folds of 25 patients; 43 primary-eligible patients distributed 9/9/9/8/8; all nine k/gap aggregate counts reproduced; official eligibility comparisons reported with zero mismatches; exact-duration split generation and the exact-data leakage validator reported 18/18 checks passing. This validates split/annotation logic, not the actual model-consumed window manifests. Edward's prior-exposure confirmation, consumed-window audit, QC-mask verification, and tuning/cutoff provenance remain mandatory before primary scoring.

**Generated split hashes (SHA-256; from `make_folds.py` output):**

| File | SHA-256 |
|---|---|
| `splits_exact/folds.csv` | `926aed048cce1504bf5292a62a65f763b496393aa22a8a02cbc1e327552f0050` |
| `splits_exact/periods_k.csv` | `e19ab571aea93afef7d8067441ed67588c0a8eb0978a7809527854af97e1319c` |
| `splits_exact/donors.csv` | `577dbe664179e0ab8db098173bc41cf66e1a05cc5290273b00af4733c15bb2f9` |

Recompute and compare these hashes before freezing; they are not hashes of this protocol document.

## 11. Stopping and narrowing rules (fixed now)

- **Generic headroom (pilot):** median generic AUROC was 0.9200 across 46 Group A patients (5-fold OOF). This is within the prespecified [0.60, 0.97] stop/debug bounds. The full patient-level distribution should be retained alongside the median; the threshold rule is not triggered by this median.
- **Run order refuted by the authors:** "later" is replaced by "later in run order", or the study is stopped.
- **Personalization already published or in press (confirmed by the authors):** switch to the backup project.
- **Primary result:** reported whatever its sign or size.

## 12. Limitations carried over (copy into the paper)

- Run order is chronological per dataset authors, but physical overlap between runs is unknown; cumulative recorded EEG time excludes unrecorded inter-run time.
- Raw EEG quality control was incomplete when the pilot ran.
- Pilot/primary disjointness is reported by Tanishq; the actual ID comparison and access log should be retained.
- The pilot settings were compared on exploratory data.
- The pilot SD is from k=1; the primary endpoint is k=3.
- The pilot mean gain (+0.0167) is about half the detectable gain (0.0343).
- Five centres, one device, 2 channels; no age or centre fields. Claims are limited to gains within a monitoring stay.

## 13. Deviations log (append after freeze; label every entry exploratory)

| Date | What changed | Why | Label |
|---|---|---|---|
| 2026-11-04 | CBraMod named as strongest model; no montage feature for the probe (A2) | Day-3 rule result; keep the selected configuration | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-04 | Numeric QC definitions; exact background-subsample draw; 1e-6 s test-boundary tolerance (A3) | Implementation details fixed | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-08 | Overlapping annotations: earliest-onset assignment (A3c) | v1.0 silent; sub-055 | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-08 | Straddling seizures: tail windows kept, not a test seizure, alarms on the tail ignored (A3d) | v1.0 silent on event handling | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-04 | Montage categorical feature (run-wise); fixed LightGBM hyperparameters (A4) | Generalized-montage channel meaning; mixed-montage recordings; reproducibility | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-04 | w chosen per outer fold by nested, sealed rehearsal at k=3 (A4b), replacing w=1 | Restore the proposal's training-fold simulation; pilot choice was at k=1 | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-04 | AUPRC gain and sensitivity at 1/2/5 FA/day secondaries (A5) | AUROC overstates usability at ~1:800 prevalence (pilot) | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-04 | Postprocessing rule; FA-rate cut-offs replace Youden's J (A6, A7) | Specify event metrics | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-08 | Per-patient reading of the test-period training rule (A8) | Standard leave-patients-out; strict costs power (pilot SD 0.094 vs 0.067) | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |
| 2026-11-04 | Detectable effect 0.0343 → 0.0331 (A9) | Exact-gap pilot SD | Pre-outcome amendment v1.1 (not outcome-informed; v1.0 §14 step 6) |

| 2026-11-09 | Scope of the v1.1 A15 pre-scoring gates: the open gates (Tanishq's test-window rebuild, the CBraMod leak audit and learning-rate/epoch grid, the event-scorer spec) block only the analyses that use those artefacts (cross-checks against `test_windows/`, CBraMod, event metrics). LightGBM window-level analyses (AUROC, AUPRC) proceed once their own G1-G4 leak checks pass | To finish on schedule; none of these gates is an input to the LightGBM window-level results (`personalize.py` selects its own test windows) | Pre-outcome deviation (decided by Sindhya 2026-11-09 before any primary-43 score existed) |
| 2026-11-09 | A7 clarification: false alarms used to choose a cut-off are counted after the complete event pipeline (A6 steps plus the 90 s merge and 5 min split, event spec §4 steps 2-5), exactly as on the test period | An operating point must be defined by the same quantity that is reported (A5); answers event spec D10 | Pre-outcome deviation (decided by Sindhya 2026-11-09 before any primary-43 score existed) |
| 2026-11-09 | CBraMod personalization settings (fills `prereg/prereg.md` §2.4): patient weight = the A4b w_f of each fold (w = 1 in all folds); learning rate {0.0001, 0.001, 0.01} x epochs {1, 5} chosen per outer fold by the A4b nested, sealed rehearsal at k=3 (highest mean AUROC gain; ties to the smaller learning rate, then fewer epochs) | v1.1 left the grid unspecified; same nested, sealed procedure as A4b | Pre-outcome deviation (decided by Sindhya 2026-11-09 before any primary-43 score existed) |

| 2026-11-09 | Other-patient control: the donor contributes its first k seizures **that have usable windows**. sub-122 seizure 3 (the only seizure in the dataset that QC removed entirely) is skipped, so sub-122 donates seizures 1, 2 and 4 at k=3 to sub-035 (seed 1), sub-056 (seed 1) and sub-103 (seed 0). `donors.csv` and its hash are unchanged | Frozen rule silent on donor seizures without windows; keeps k donor seizures, as the control intends. Found when the first primary scoring attempt stopped with an error at patient 9 of 43; no scores were saved or viewed | Pre-outcome deviation (decided by Sindhya 2026-11-09 before any primary-43 score existed) |

| 2026-11-13 | A7 cut-off denominator: "false alarms per 24 h of P_k background" uses the recorded hours covered by the background windows actually scored, i.e. the union of the 2 s intervals of QC-valid, seizure-free, unmasked P_k windows (the rows of `pk_scores_primary_k3_g6.parquet`; 1,770.93 h over the 43 primary patients). The generic cut-off uses the same interval-union definition on training-fold background windows. The test-period false-alarm denominator is unchanged (event spec D3: primary = all recorded test hours, secondary = usable hours) | A7 did not define the background-hours denominator; the scored windows are the only time in which an alarm can occur | Pre-outcome clarification (decided by Sindhya 2026-11-13 before any event-level metric was computed) |
| 2026-11-13 | A7 generic cut-off data: for outer fold f, all label-0 windows of every training-fold patient's full recordings, scored by fold f's generic model (`generic_trainfold_scores/`, column `generic_fold{f}`), not the 10:1 training subsample. Other patients' later recordings are included under the per-patient rule (A8) | A7 pools "training-fold patients' recorded hours"; the subsample is not a contiguous recording, so smoothing, episodes and refractory periods cannot be applied to it | Pre-outcome clarification (decided by Sindhya 2026-11-13 before any event-level metric was computed) |

| 2026-11-15 | Exploratory cohort-size scaling: generic model trained on nested random subsets of 10/25/50 training-fold patients (5 draws), k=3 gain vs n; estimates only (CS1–CS5) | Explain the small primary gain relative to small-cohort studies | **Exploratory, outcome-informed** (written after `results-v1.1`); amendment v1.2-CS, tag `prereg-v1.2-cs` |
| 2026-11-16 | Post hoc significance test for the v1.2-CS cohort-size trend, overriding CS3 ("no p-values"): per patient, OLS slope of draw-averaged AUROC gain (personalized - generic) on log2(n) over n = 10, 25, 50, 100 (n = 100 from v1.1); two-sided one-sample t-test of the 43 slopes against 0 (main), sign-flip permutation test of the same slopes (100,000 flips, seed 0) as robustness. No other test is run | Requested by Sindhya; whether it appears in the paper is decided later | **Post hoc, decided after seeing the v1.2-CS results.** Exploratory; must be labelled post hoc if reported; does not change the v1.1 confirmatory result |
| 2026-11-30 | Reviewer-requested robustness analyses: R1 same-28 k-curve with background fixed at P_1 for k = 1, 3, 5; R2 CBraMod with patient-specific embedding normalization and partial fine-tuning; estimates only | Separate seizure count from background exposure; test whether the CBraMod null depends on the frozen-probe choice | **Exploratory, outcome-informed** (requested after `results-v1.1`); amendment v1.3, tag `prereg-v1.3` |
| 2026-11-30 | Reviewer-requested robustness check: generic model trained on the official SeizeIT2 training split (sub-001 to sub-096); k = 3 personalized and background-only scored on primary patients in sub-097 to sub-125; estimates only | Check that the result does not depend on our fold assignment | **Exploratory, outcome-informed**; amendment v1.4, tag `prereg-v1.4` |
| 2026-12-16 | Extend rehearsal grids below their boundary: LightGBM w ∈ {0.25, 0.5} added to {1, 5, 10, 20}; CBraMod R2b lr 1e-6 added to {1e-5, 1e-4, 1e-3}; re-select per fold by nested rehearsal; score the 43 at the new settings; estimates only | Rehearsal chose the smallest candidate in every fold for both models | **Exploratory, outcome-informed**; amendment v1.5, tag `prereg-v1.5` |
Full text of these entries: `prereg_amendment_v1.1.md` (tag `prereg-v1.1`).

## 14. Freeze record and pre-scoring gates

**Freeze statement (2026-11-02):** The scientific analysis design in this document is frozen before primary outcome scoring. This freeze does not assert that all implementation audits are complete. The following items are outstanding and must pass or be resolved before primary scoring:

- [ ] Edward confirms whether `features_full/` included any primary-43 patients and whether any primary patient/model/test period was trained on, tuned, scored, or inspected for model outcomes.
- [ ] Model-consumed window manifests are audited for patient/fold separation, period boundaries, masked seizure windows and test-window exclusion from training/tuning/cutoff selection.
- [ ] QC masks and window labels are verified against the frozen definitions; retain audit output.
- [ ] Hyperparameter, early-stopping, class-weight, preprocessing, and threshold/cutoff provenance is documented.
- [ ] Pilot/primary ID overlap is independently recorded in `access_log.md` (Tanishq reports zero overlap for Group A, Group B, and primary 43).
- [ ] The access log is reconciled with team access and any primary descriptive inspection (including Tanishq's sub-001 seizure/non-seizure feature sanity check: line length mean 1940 vs 1639; no model/AUROC and no design change).
- [ ] Sex metadata counts are confirmed before any sex subgroup counts are reported; subgroup analyses remain effect-size/CI only.
- [ ] Generic Group A patient-level AUROC distribution is saved alongside median 0.9200.

**Completed/available at freeze:**
- [x] Tanishq confirmed chronological run numbering (not consecutive days); physical run overlap remains unknown.
- [x] Tanishq approved five folds, seed 0, stratification, same-montage/different-fold donors with ≥k seizures, and donor seeds 0/1 averaged.
- [x] Tanishq agreed primary analysis: LightGBM, k=3, 6-hour gap, mean patient-level window AUROC gain, paired two-sided t-test α=.05, patient bootstrap 95% CI (10,000 resamples, seed 0).
- [x] Tanishq reports no primary test period scored by him; his primary-patient exposure was annotation/eligibility/QC/run-order checks and the sub-001 descriptive feature sanity check noted above, not model AUROC.
- [x] Exact-duration `splits_exact/` generated; 5 folds × 25; primary eligible per fold 9/9/9/8/8; all nine eligibility totals reproduced.
- [x] Exact split/annotation validator reported 18/18 checks passing. Actual model-consumed windows still require audit.
- [x] Pilot Group B IDs listed in Section 4; Tanishq reports pilot groups and primary cohort are disjoint.
- [x] Primary scoring not run as of freeze, according to current team reports. Edward's confirmation remains pending.
- [x] 883 seizure annotations vs 886 reported in the paper is documented.

### Frozen split hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `splits_exact/folds.csv` | `926aed048cce1504bf5292a62a65f763b496393aa22a8a02cbc1e327552f0050` |
| `splits_exact/periods_k.csv` | `e19ab571aea93afef7d8067441ed67588c0a8eb0978a7809527854af97e1319c` |
| `splits_exact/donors.csv` | `577dbe664179e0ab8db098173bc41cf66e1a05cc5290273b00af4733c15bb2f9` |

These hashes identify the split artifacts; they are not the hash of this protocol document. Recompute on disk before scoring. The validator's hash-printing path must point to `splits_exact/` (not the older `splits/`) so its displayed hashes are correct.

### Versioning and timestamp

1. Save this file as `prereg.md` in the project repository.
2. Commit it and the split artifacts (or their stable manifest) in Git. Do not include EEG or derived patient features in a public repository.
3. Tag the commit `prereg-v1.0`.
4. Push the commit/tag to the team remote and create an external timestamped record (e.g., OSF registration or a timestamped mentor/team email containing the protocol SHA-256 and split hashes). Record URL/location, timestamp, and hashes in `access_log.md`.
5. **Do not run primary scoring until all pre-scoring gates above are resolved and the external timestamp is recorded.**
6. Implementation corrections that do not alter the frozen analysis design may be made and logged. Any design change after freeze must be entered in the Deviations log with date, rationale, and whether it was outcome-informed; outcome-informed analyses are exploratory.

The local Git tag alone is not an independent external timestamp.
