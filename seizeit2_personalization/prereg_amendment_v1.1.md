# Protocol amendment v1.1

**Amends:** `prereg.md` v1.0 (tag `prereg-v1.0`, 2026-11-02). v1.0 text is not edited; where this
amendment conflicts with v1.0, this amendment applies.
**Drafted:** 2026-11-04. **Frozen:** 2026-11-08, git tag `prereg-v1.1`.
**Status:** FROZEN. All design decisions below are fixed. The remaining items in A15 are
implementation and audit gates that must pass before primary scoring; none changes the design.

**Who decided.** Decisions marked *(Sindhya, 2026-11-08)* were made by Sindhya Selvarajan
(protocol owner) to freeze on schedule, following the recommendations recorded in this file, and
were circulated to the team for ratification. Any objection received after the tag is handled as a
logged deviation (v1.0 Section 13), not by editing this file.

**Pre-outcome statement.** As of freezing, no model has been scored on any primary-43 test period
(team reports and code guards; `logs/access_log.md` rows 10, 13, 15, 20, 24, 26, 29, 31). Every
change below was informed only by pilot patients (Group A, Group B), by annotation/window audits,
or by team discussion, not by primary-cohort outcomes. These entries are pre-outcome amendments,
not exploratory deviations.

---

## A1. Why an amendment

v1.0 was tagged before several team-agreed items were written in (access log row 18). The Week 2
plan required the freeze to follow the background-only, shuffled and exact-gap pilot results;
those came in after the tag (rows 15, 16, 21). Implementation audits then found cases v1.0 did not
cover (A3c, A3d, A4 run-wise montage).

## A2. Strongest model is named: CBraMod + linear probe

- Model: `braindecode/cbramod-pretrained` (braindecode 1.8.1), frozen, with a linear probe on its
  800-dimensional window embeddings.
- Chosen by the day-3 rule committed before the probe ran (`results/day3_rule.json`): median
  per-patient AUROC 0.781 ≥ 0.70 on 8 held-out patients, none in the primary 43 (checked
  2026-11-04). EEGNet is not run.
- The proposal named BIOT and LaBraM as examples; CBraMod is a substitution under the same day-3
  rule (see `prereg/prereg.md` §2.2 for the screening).
- Personalization: continue training from the patient's generic probe (`docs/decisions.md` W2-2).
  Learning-rate/epoch rehearsal is nested so it never involves the test patient's fold (W2-3).
- **No montage feature for the probe** *(Sindhya, 2026-11-08)*: the probe keeps its day-3
  configuration (embeddings only), so the secondary model is unchanged from the check that
  selected it.
- Generic probe training follows the A8 rule (run `scripts/train_generic_strong.py` **without**
  `--strict-test-periods`).
- The secondary model never replaces the primary (unchanged from v1.0).

## A3. Window and QC definitions (numeric)

Per 2 s window, 1 s step, built within each run only (the last window ends at run end; total
41,851,646 windows):

| Rule | Definition |
|---|---|
| `impd` | window overlaps any `impd` event |
| Flat | SD < 0.5 µV on either channel |
| Saturated | ≥ 5% of samples within 1% of the EDF header physical min/max on either channel |
| Seizure label | 1 = fully inside a seizure; 0 = no overlap; partly overlapping windows dropped |
| Filtering | 0.5–40 Hz band-pass + 50 Hz notch (MNE), per whole run at 256 Hz |
| Strongest model input | the same filtered run resampled to 200 Hz, then windowed (2 × 400 samples) |

**Generic background subsample (verified 2026-11-04, access log row 26).** For each patient,
`np.random.default_rng([0, patient_number]).choice(background_row_indices, size=10 * n_seizure_windows,
replace=False)`, where indices are positions of label-0 rows in that patient's `features/` file
order. This reproduces `background_subsample/` exactly; all 50,512 seizure windows are kept;
499,397 background windows; ratio exactly 10:1 except sub-090 (all background kept).

Flat and saturation are evaluated on the unfiltered signal (`docs/decisions.md` W2-5).
A patient whose QC removes all test seizure windows or all test background windows is excluded
from the primary analysis and the exclusion is reported. A patient whose QC removes all windows of
any of the first k seizures is excluded at that k and reported. Currently, QC removes no
primary-43 seizure (only sub-122 run 24, outside the 43; access log row 25).

**Test-window boundary.** A test window is any window whose start is at or after the frozen test
boundary, compared with a 1e-6 s tolerance: boundaries are whole seconds, but
`test_first_run_offset_s` carries floating-point residue (e.g. 8525.000000000005) from the
hours-to-seconds conversion (access log row 33).

## A3b. Recorded descriptive facts (no design change)

- Sex from `participants.tsv` (verified 2026-11-04, access log rows 22-23): 125 patients = 62 F /
  63 M; primary 43 = 22 F / 21 M. The data paper/README report 51 female; asked the author.
  The sex breakdown stays effect-size/CI only (v1.0 Section 9). Report counts from
  `participants.tsv` and note the discrepancy.
- Licence field in `dataset_description.json` is CC0; the paper states CC BY-NC-ND 4.0. Until
  the author answers, the repository holds code, protocol and split lists only (v1.0 Section 2).
- Runs are chronological per the author (not consecutive days), so recorded-hour gaps are a
  lower bound on elapsed time. Overlap between runs is still unconfirmed.
- No acquisition times exist (no `*_scans.tsv`; events.tsv dateTime is a placeholder).

## A3c. Overlapping seizure annotations: earliest-onset assignment

Found by Edward's candidate-window audit (access log row 27). The only overlapping annotations in
SeizeIT2 are sub-055 seizures 1-5 (run 1, 40004-41315 s): each overlaps the next by 24-27 s, so
they read as one ~22-minute event annotated as five segments. sub-055 is in the primary 43 (and
the k=1 and k=5 cohorts) and is a donor for sub-022 (k=1, seed 1), sub-116 (k=3, seed 0) and
sub-121 (k=3, seed 1). v1.0 does not say how a window inside two seizures is counted.

**Rule** *(Sindhya, 2026-11-08)*: a window fully inside two seizure annotations belongs **only to
the earlier-onset seizure**. Seizure numbering, eligibility, periods and split hashes are
unchanged; each window is used once; per-seizure equal weight applies to each seizure's own
windows. The same rule applies to donor seizures. Implemented as `--overlap-rule earliest`
(the code default).

sub-055 windows per seizure: 401, 457, 341, 99, 8. After the frozen 60 s masking of later
seizures: k=1 keeps 315 windows of seizure 1; k=3 keeps 401, 457, 258; k=5 keeps all five.
Caveat, reported: at k=5, seizure 5 (8 windows) carries 1/5 of the seizure weight.

Not chosen: merging the five annotations into one seizure (would change sub-055's seizure count,
eligibility, periods and the frozen split hashes after the v1.0 freeze); counting shared windows
under each seizure (uses some windows twice). The test period is unaffected (it starts ≥ 6
recorded hours later), and event matching already handles overlaps (event spec D5).

## A3d. Seizures straddling the test boundary

Found by Tanishq while building `test_windows/` (access log row 32). In two configurations a seizure
starts in the gap and ends after the test boundary: sub-060 (run 2; starts 135 s before, ends 14 s
after; k=1 and k=3 at 12 h) and sub-072 (run 19; starts 327 s before, ends 115 s after; k=1 and k=3
at 24 h). No other eligible configuration has one; the primary k=3, 6 h analysis is unaffected.

Frozen behaviour, kept (no deviation):
- Window level (AUROC, AUPRC): every window starting at or after the boundary is a test window,
  labelled from the annotations (v1.0 Section 3), so the tail windows are test windows labelled
  seizure. `test_windows/` and `code/personalize.py` both do this.
- Seizure level: a test seizure is one whose onset is at or after the boundary
  (`seizeit2_protocol.compute_period`), so a straddling seizure is not a test seizure
  (`n_test_seizures` = 19 for sub-060 at 12 h and 2 for sub-072 at 24 h).

**Event metrics** *(Sindhya, 2026-11-08)*: a straddling seizure is not in the sensitivity
denominator, and an alarm overlapping its tail counts as **neither a detection nor a false alarm**.

## A4. Feature model: montage feature and fixed hyperparameters

- **Montage feature** *(Sindhya, 2026-11-04)*: `EEGMontage` (`left`, `right`, `generalized`) is
  added to the feature model (LightGBM only) as a categorical feature, for generic, personalized
  and control variants alike. Reason: for `generalized` patients (BTEleft + BTEright) channel 2
  and the cross-channel correlation are not the cross-head channel, so pooled features have
  different meanings by montage. Caveat: the pilot settings (10:1, 60 s) were chosen without this
  feature; w is chosen by A4b.
- **Montage is a property of the recording, not the patient** *(Sindhya, 2026-11-08; Edward's
  patch)*. sub-069 and sub-070 switch from right to left montage in their last run (neither is
  eligible anywhere; both enter generic training, and both donate k=1 seizures recorded in their
  right-montage runs). The montage feature is assigned per run. Every eligible P_k/T_k and every
  donated seizure has a single montage matching the recipient (checked on all 367 eligible
  periods and 286 donor assignments; `personalize.py` asserts it).
- **LightGBM hyperparameters** (confirmed by Edward, access log rows 28 and 31): `n_estimators=350`,
  `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=100`, `colsample_bytree=0.9`,
  `random_state=0`, `n_jobs=4`. No early stopping. Class balance by sample weights
  (`total / (2 * n_class)` per class), as in v1.0 §6. Official `features/` and the fixed
  `background_subsample/`.

## A4b. Patient weight w: nested, automated selection (replaces v1.0 "w = 1 (pilot)")

*(Sindhya, 2026-11-04; confirmed 2026-11-08.)* The proposal's rule ("one value from {1, 5, 10,
20}, chosen by simulated personalization on training-fold patients") is restored. v1.0 had replaced
it with w=1 from the k=1 pilot. That pilot choice was made at k=1, on the first pilot
(next-whole-run test start), and without the montage feature.

Procedure, run by the personalization pipeline and fixed here before it runs:

1. For each outer fold f, the rehearsal patients are the k=3, 6 h eligible patients in the other
   four folds. The test patients of fold f never contribute to their own w.
2. For a rehearsal patient in fold g, the generic model is the nested 3-fold LightGBM trained on
   the folds other than f and g, with the same generic-training rule (v1.0 Section 6, A4, A8).
3. Personalize that patient at k=3 with each w in {1, 5, 10, 20} using the v1.0 Section 6 rule
   (all P_3 windows, first 3 seizures, masking, class and per-seizure weights). Score
   window-level AUROC on that patient's native T_3 windows. Gain = personalized - generic.
4. w_f = the w with the highest mean gain over fold f's rehearsal patients. Ties go to the smaller w.
5. w_f is used for every variant (personalized k=1/3/5, background-only, other-patient) of every
   test patient in fold f. w may therefore differ by fold (deviation from the proposal's "same w
   for every test patient"; needed so no test patient influences its own setting).
6. **Sealing.** The rehearsal scores include primary-43 test windows. `code/select_w.py` validates
   the rehearsal table (fold isolation, nested exclusions, completeness, fixed generic AUROC
   across w) and reports only w_f per fold plus the SHA-256 of the rehearsal table. Nobody
   inspects rehearsal gains until primary scoring is complete. The hash and w_f values go in the
   access log.

Limitation: rehearsal touches the same patients' test windows as the final analysis (each patient
is rehearsed only for other folds' settings). This is standard nested cross-validation; it is
reported.

## A5. Secondary endpoints (estimates with patient-bootstrap 95% CI; no hypothesis test)

1. **Per-patient window AUPRC gain** at k=3 (personalized minus generic), on the same T_3 windows
   as the primary endpoint. Reported as a mean with a patient-level bootstrap CI (10,000
   resamples, seed 0). Per-patient AUPRC depends on each test period's seizure prevalence, so it
   is not pooled and is never primary.
2. **Event sensitivity at 1, 2 and 5 false alarms per 24 h**, after the A6 postprocessing, for
   generic, personalized k=1/3/5, background-only, other-patient and threshold-only. These are
   **comparison operating points only**; none is claimed to be clinically acceptable.

The single confirmatory test (v1.0 §8–9) is unchanged.

## A6. Postprocessing and event scoring

- **Postprocessing (Edward's `smooth30_refractory300`; access log rows 28 and 31):**
  1. Causal (trailing) moving average of the window probabilities over 30 windows (the current
     and previous 29 at the 1 s hop), within one run.
  2. The moving average resets across gaps in valid windows (dropped QC windows) as well as at
     run boundaries.
  3. An episode is a run of consecutive windows whose smoothed score is ≥ the cut-off. Each
     episode raises one alarm. No minimum alarm duration.
  4. 300 s refractory, starting at the **end of the previous accepted alarm episode**. Nothing
     carries across runs.
  - Edward's exploratory Group A selection used a fixed threshold of 0.90 (46.67% event
    sensitivity at 3.82 false alarms/24 h, Group A OOF). That threshold is **not** used; cut-offs
    follow A7.
- **Matching:** any-overlap as in `docs/event_scorer_spec.md` (§2 tolerances: 30 s pre-ictal,
  60 s post-ictal, merge < 90 s, split > 5 min; D1–D6), applied to the postprocessed alarms;
  straddling seizures as in A3d.
- **Supersedes spec D7 (Youden's J)** *(Sindhya, 2026-11-08)*: cut-offs are set by false-alarm
  rate (A7). Nikash updates `docs/event_scorer_spec.md` to match (A15); the spec is an
  implementation of this rule.

## A7. Cut-off rules

For each false-alarm target r ∈ {1, 2, 5} per 24 h:

| Variant | Cut-off chosen on | Rule |
|---|---|---|
| Generic | training-fold patients' background windows | lowest cut-off giving ≤ r postprocessed false alarms per 24 h, pooled over training-fold patients' recorded hours |
| Personalized (k=1/3/5), background-only, other-patient | the test patient's P_k background windows (masked windows excluded) | lowest cut-off giving ≤ r postprocessed false alarms per 24 h of P_k background |
| Threshold-only | the test patient's P_k background, applied to **generic** scores | same rule; only the cut-off changes |

The test period is never used. AUROC and AUPRC need no cut-off.

## A8. Training-data rule for test-period windows: per-patient

**Rule** *(Sindhya, 2026-11-08)*: a patient's own windows (including their own test period) never
train, tune or set a cut-off for any model used on that patient; this is guaranteed by fold
isolation (the generic model for a patient in fold f uses only folds ≠ f) and by the P_k-only
personalization rule. Generic models **may** use other patients' full `background_subsample/`
windows, including those patients' test periods. This clarifies v1.0 §10.2 ("no test-period window
appears in any training set"): "test-period window" refers to the test patient's own test period.
Leak check G4 is run in `per-patient` mode; G1 (fold isolation) enforces the rule.

Why (pilot only, access log row 29; counts from `background_subsample/`):
- The strict reading removes 56.6% of generic training windows and 57.6% of seizure windows (564
  of 883 seizures lie in some patient's test period; sub-073 loses 99% of its seizure windows).
- Group B pilot, k=1: generic median AUROC 0.916 (per-patient) vs 0.925 (strict), but the SD of
  the per-patient gain is 0.067 vs 0.094. At n=43 and dz=0.44 that is a detectable gain of about
  0.030 vs 0.041 AUROC.
- Per-patient is standard leave-patients-out cross-validation; strict guards only against other
  patients' later seizures, which carry no information about the test patient's outcome.

## A9. Sample size update (exact-gap pilot)

Exact-start 6 h k=1 pilot, 29 Group B patients: mean AUROC gain +0.00596, SD **0.07514**.
Detectable gain at n=43 (dz = 0.44): **0.0331 AUROC** (replaces 0.0343 in v1.0 §9). The pilot mean
is about one-fifth of this, so power for an effect of that size is low. A non-significant result
with a wide CI is reported as inconclusive (unchanged from v1.0).

## A10. Generic headroom record

**0.9200** is the median generic AUROC from five-fold patient-disjoint OOF evaluation on all 46
Group A patients, as recorded in v1.0 §11 (the headroom check; Edward, access log rows 28 and 31).
**0.9167** came from Edward's earlier k=1 pilot on 25 evaluable Group B patients, and 0.9112 from an
earlier exploratory Group A run; both are different evaluations. The full Group A per-patient
distribution is saved as `validation/group_A_official_oof_per_patient.csv` (46 patients, all
evaluable; AUROC 0.156-0.999, median 0.9200; exactly the team's Group A). Two Group A patients are
below 0.60: sub-036 (0.156) and sub-063 (0.547). sub-036 was also the outlier in the day-3 CBraMod
check (0.30); reported as is.

## A11. Exploratory analyses (pilot patients only; not confirmatory)

- Shuffled-seizure diagnostic (6/29 evaluable; not gap-matched): reported as exploratory.
- **Order-ignored (leave-one-seizure-in) k=1 analysis on the 29 Group B patients**, requested by
  Kiran (access log row 21). On identical windows in 25 patients, order-ignored minus time-ordered
  mean AUROC gain = +0.0042 (exploratory 95% CI -0.0023 to +0.0115). Past-vs-future comparison: 9
  patients, -0.020 (CI -0.081 to +0.027). The pilot does not show that ignoring time order inflates
  the gain, but it is small and imprecise. In the paper this is an exploratory pilot result
  motivating the time-ordered design, not evidence about the primary cohort.
- False-alarm characterization (Tanishq, `SeizeIT2/false_alarm/`).
- Pilot observation to be tested by the preregistered controls, not a conclusion: at 5 FA/day,
  background-only recovered most of the k=1 event-level gain (22/45 vs 23/45; generic 17/45).

## A12. Donor assignments kept as frozen

*(Sindhya, 2026-11-08.)* In 11 (patient, k) pairs, seeds 0 and 1 drew the same donor (5 primary
patients at k=3: sub-074, 086, 097, 101, 112; list in `validation/donors_and_groups_2026-11-04.txt`).
The frozen rule allows this, so `donors.csv` and its hash are unchanged. Those patients effectively
have one donor; averaging the two (identical) fits is reported as is.

## A13. Software that produces the scores

*(Sindhya, 2026-11-08.)* Feature-model scores (primary and all LightGBM variants, and the A4b
rehearsal) are produced by `code/personalize.py`; statistics by `code/score_primary.py`; the full
order of steps is `code/run_week3.sh`. `personalize.py` reproduces Edward's pilot within noise
(access log row 26), Edward reviewed its weighting and masking (row 31), and its test-window
selection matches Tanishq's `test_windows/` (row 33). The CBraMod probe is produced by Nikash's
`scripts/train_generic_strong.py` pipeline.

## A14. Deviations log entries (copied into v1.0 §13)

| Date | What changed | Why | Label |
|---|---|---|---|
| 2026-11-04 | CBraMod named as strongest model; no montage feature for the probe (A2) | Day-3 rule result; keep the selected configuration | Pre-outcome amendment |
| 2026-11-04 | Numeric QC definitions; exact background-subsample draw; 1e-6 s test-boundary tolerance (A3) | Implementation details fixed | Pre-outcome amendment |
| 2026-11-08 | Overlapping annotations: earliest-onset assignment (A3c) | v1.0 silent; sub-055 | Pre-outcome amendment |
| 2026-11-08 | Straddling seizures: tail windows kept, not a test seizure, alarms on the tail ignored (A3d) | v1.0 silent on event handling | Pre-outcome amendment |
| 2026-11-04 | Montage categorical feature (run-wise); fixed LightGBM hyperparameters (A4) | Generalized-montage channel meaning; mixed-montage recordings; reproducibility | Pre-outcome amendment |
| 2026-11-04 | w chosen per outer fold by nested, sealed rehearsal at k=3 (A4b), replacing w=1 | Restore the proposal's training-fold simulation; pilot choice was at k=1 | Pre-outcome amendment |
| 2026-11-04 | AUPRC gain and sensitivity at 1/2/5 FA/day secondaries (A5) | AUROC overstates usability at ~1:800 prevalence (pilot) | Pre-outcome amendment |
| 2026-11-04 | Postprocessing rule; FA-rate cut-offs replace Youden's J (A6, A7) | Specify event metrics | Pre-outcome amendment |
| 2026-11-08 | Per-patient reading of the test-period training rule (A8) | Standard leave-patients-out; strict costs power (pilot SD 0.094 vs 0.067) | Pre-outcome amendment |
| 2026-11-04 | Detectable effect 0.0343 → 0.0331 (A9) | Exact-gap pilot SD | Pre-outcome amendment |

## A15. Pre-scoring gates (implementation and audit; do not change the design)

Completed:
- [x] Edward: `features_full/` covered only the 75 pilot patients; no model trained, tuned or
      scored on any primary-43 patient (access log row 24; v1.0 §14 gate 1).
- [x] Window labels and drops verified against the frozen definitions on all 41.5 M feature
      windows (row 25). Which dropped windows were `impd` vs flat vs saturated is in Tanishq's
      `qc_log.csv`.
- [x] Group A per-patient generic AUROCs saved (A10; v1.0 §14 gate).
- [x] Pilot/primary disjointness recorded (rows 13, 19).
- [x] Rehearsal and scoring pipeline validated on Group B pilot (rows 26, 29); test-window
      selection cross-checked against Tanishq's files (row 33).

Before primary scoring:
- [ ] External timestamp of v1.0 and v1.1 (SHA-256 of `prereg.md`, this file and the split
      files posted in the team channel); record in `logs/access_log.md`.
- [ ] Tanishq rebuilds `test_windows/` with the 1e-6 s boundary tolerance (A3); cross-check
      re-run shows 0 differences.
- [ ] Nikash reruns the CBraMod generic probes under A8 (no `--strict-test-periods`) and sends
      `consumed_windows.csv.gz`; `code/check_generic_runs.py --mode per-patient` passes.
- [ ] Nikash updates `docs/event_scorer_spec.md` to A6–A7 (before event metrics are computed).
- [ ] `run_week3.sh` leak checks (G1–G4, per-patient) pass for every LightGBM configuration.
