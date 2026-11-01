# Any-overlap event scorer: specification

> **Status:** decisions made 2026-11-01. One item (§2, tolerances and merging) is pending team
> confirmation. Fixed before any test period is scored; changes afterwards are exploratory.
> Guiding rule: adhere to the proposal; where the proposal is silent, add no tunable settings.

## 1. Purpose

AUROC (the primary endpoint) ranks windows and needs no cut-off. A deployed device instead
raises **alarms**. This scorer turns per-window scores into alarms and matches them to annotated
seizures, giving per patient and variant:

- **Event sensitivity**: the share of test seizures with at least one overlapping alarm (proposal definition).
- **False alarms per 24 h of test recording** (proposal definition).

Proposal requirements: "any-overlap matching; generic cut-off set on training patients;
personalized cut-off on the patient's personalization period"; "own any-overlap scorer";
"implement one documented any-overlap rule"; the threshold-only control is scored on these
metrics; no "acceptable" false-alarm number is invented.

## 2. Matching parameters (PENDING TEAM CONFIRMATION)

The proposal says "any-overlap" without parameters. We adopt the SzCORE any-overlap defaults
(Dan et al., arXiv 2402.13005; `timescoring`, EPFL), the standard definition of that method:

| Parameter | Value |
|---|---|
| Matching | an alarm detects a seizure if they overlap |
| Pre-ictal tolerance | 30 s before seizure onset |
| Post-ictal tolerance | 60 s after seizure offset |
| Merge | alarms separated by < 90 s are merged |
| Maximum alarm duration | alarms longer than 5 min are split |

Question for the team: confirm these, or use plain overlap with no tolerance and no merging.

## 3. Decisions

| # | Question | Decision | Reason |
|---|---|---|---|
| D0 | Implementation | Own code, checked against `timescoring` on the toy cases (§5) where the rules coincide | The proposal requires our own scorer; agreement with the reference implementation guards against bugs |
| D1a | Window timestamp | Window **centre** (start + 1 s) | Windows were labelled by their midpoint; using the same point keeps alarms and labels aligned |
| D1b | Alarm extent | From the centre of the first positive window to the **end** (start + 2 s) of the last | The alarm covers all signal that triggered it |
| D1c | Minimum alarm duration | **None** | The proposal specifies none; a minimum would add a tunable setting. Also the SzCORE default |
| D2 | Dropped windows (`impd`, flat, saturated) | Count as "no alarm": an alarm interrupted by dropped windows splits, and the 90 s merge may rejoin it | Simplest; adds no setting |
| D3 | False-alarm denominator | **Primary:** all test-period recorded hours ("per 24 h of test recording"). **Secondary:** test hours minus dropped windows | Primary follows the proposal's wording; secondary measures the detector when it could alarm, and is not inflated by broken data |
| D2b | Seizures entirely inside dropped windows | **Primary:** stay in the sensitivity denominator ("share of test seizures"). **Secondary:** sensitivity excluding them; report how many | Primary follows the proposal's definition; secondary avoids penalising the detector for seizures it never saw |
| D4 | Run boundaries | Alarms are **never merged across runs**; an alarm ends at its run's end | Time between runs is unknown; the project never treats recorded time as clock time. No seizure crosses a run boundary in SeizeIT2 |
| D5 | Many-to-many matches | SzCORE rule: an alarm overlapping several seizures detects each of them; extra alarms on an already-detected seizure are not false alarms | Standard; comparable with published work. 4 seizure pairs overlap in SeizeIT2 |
| D6 | Aggregation | Per patient, then averaged across patients (mean, with patient-bootstrap 95% CI) | "One data point = one patient"; same reasoning as the day-3 median per-patient AUROC |
| D7 | Threshold rule | Maximise **Youden's J** (sensitivity + specificity − 1 on windows) on the permitted data: training-fold patients for generic, the patient's personalization period for personalized | Neutral and standard; needs no invented false-alarm target, which the proposal rules out |

## 4. Pipeline

1. Window scores at 1 Hz (2 s windows, 1 s hop); timestamp = window centre (D1a).
2. Binarize: `score >= threshold` (D7). Dropped windows are "no alarm" (D2).
3. Consecutive positive windows form an alarm (D1b), within one run only (D4); no minimum length (D1c).
4. Merge alarms < 90 s apart and split alarms > 5 min (§2), never across runs.
5. Match to seizures with the §2 tolerances; count detected seizures and false alarms (D5).
6. Per patient: sensitivity (primary and secondary, D2b) and false alarms per 24 h (primary and secondary, D3).
7. Aggregate across patients (D6).

## 5. Outputs (per patient × variant)

`n_seizures, n_seizures_fully_dropped, n_detected, sensitivity, sensitivity_seen_only,
n_false_alarms, test_hours, usable_test_hours, fa_per_24h, fa_per_24h_usable, threshold, threshold_source`

## 6. Toy timelines (unit tests in Week 4)

Times in seconds within one run; threshold already applied; §2 parameters.

| # | Seizures | Alarms | Expected | Why |
|---|---|---|---|---|
| T1 | [100, 160] | [120, 130] | TP 1, FP 0 | plain overlap |
| T2 | [100, 160] | [200, 210] | TP 1, FP 0 | starts 40 s after offset, inside 60 s post tolerance |
| T3 | [100, 160] | [230, 240] | TP 0, FP 1 | 70 s after offset, outside tolerance |
| T4 | [100, 160] | [75, 80] | TP 1, FP 0 | ends 20 s before onset, inside 30 s pre tolerance |
| T5 | none | [500, 510], [550, 560] | FP 1 | 40 s apart, merged into one alarm |
| T6 | none | [500, 510], [700, 710] | FP 2 | 190 s apart, two alarms |
| T7 | [100, 160], [170, 230] | [150, 180] | TP 2, FP 0 | one alarm detects both seizures (D5) |
| T8 | [100, 160] | [100, 110] + dropped [110, 130] + [130, 150] | TP 1, FP 0 | split by dropped windows, rejoined by the merge (D2), overlaps the seizure |
| T9 | [100, 160] | none | TP 0, sensitivity 0 | missed seizure |
| T10 | run A ends at 1000 with alarm [970, 1000]; run B starts with alarm [0, 30] | — | FP 2 | never merged across runs (D4) |
| T11 | [100, 160], entirely dropped | none | sensitivity 0 (primary); excluded (secondary) | D2b |

If the team chooses plain overlap in §2, T2, T4 and T5 change (T2 and T4 become FP 1 with the seizure missed; T5 becomes FP 2).
