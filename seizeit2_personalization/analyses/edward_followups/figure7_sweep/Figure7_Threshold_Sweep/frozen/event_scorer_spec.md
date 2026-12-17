# Any-overlap event scorer: specification

> **Status:** v3, 2026-11-09, implements frozen prereg amendment v1.1 (tag `prereg-v1.1`; A3d,
> A5–A7). Where this spec and v1.1 differ, v1.1 applies. Items marked **OPEN** must be closed
> before event metrics are computed. Fixed before any test period is scored; changes afterwards
> are exploratory.
> Guiding rule: adhere to the proposal and the frozen protocol; where both are silent, add no
> tunable settings. History: §7.

## 1. Purpose

AUROC (the primary endpoint) ranks windows and needs no cut-off. A deployed device instead
raises **alarms**. This scorer turns per-window scores into alarms and matches them to annotated
seizures, giving per patient and variant:

- **Event sensitivity**: the share of test seizures with at least one overlapping alarm (proposal definition).
- **False alarms per 24 h of test recording** (proposal definition).

Proposal and protocol requirements: "any-overlap matching; generic cut-off set on training
patients; personalized cut-off on the patient's personalization period" (v1.0 §8); "own
any-overlap scorer"; the threshold-only control is scored on these metrics; no "acceptable"
false-alarm number is invented. Amendment A5 reports event sensitivity at **1, 2 and 5 false
alarms per 24 h** as comparison operating points only; none is claimed to be clinically acceptable.

## 2. Matching parameters

Fixed by v1.1 A6: the SzCORE any-overlap settings (Dan et al., arXiv 2402.13005; `timescoring`,
EPFL), applied to the postprocessed alarms (§4 steps 2–4).

| Parameter | Value |
|---|---|
| Matching | an alarm detects a seizure if they overlap, with the tolerances below |
| Pre-ictal tolerance | 30 s before seizure onset |
| Post-ictal tolerance | 60 s after seizure offset |
| Merge | alarms separated by < 90 s are merged, never across runs |
| Maximum alarm duration | alarms longer than 5 min are split |

## 3. Decisions

| # | Question | Decision | Reason |
|---|---|---|---|
| D0 | Implementation | Own code, checked against `timescoring` on the toy cases (§6) where the rules coincide | The proposal requires our own scorer; agreement with the reference implementation guards against bugs |
| D1a | Window timestamp | Window **centre** (start + 1 s) | The middle of the 2 s the window covers; one fixed point per window |
| D1b | Alarm extent | From the centre of the first window of the episode to the **end** (start + 2 s) of its last window | The alarm covers all signal that triggered it |
| D1c | Minimum alarm duration | **None** | A6 specifies none; also the SzCORE default |
| D2 | Dropped windows (`impd`, flat, saturated) | Have no score and count as "below the cut-off": they end an episode, and the 30 s average restarts after them (A6) | A6; adds no setting |
| D2b | Seizures entirely inside dropped windows | **Primary:** stay in the sensitivity denominator ("share of test seizures"). **Secondary:** sensitivity excluding them; report how many | Primary follows the proposal's definition; secondary avoids penalising the detector for seizures it never saw |
| D3 | False-alarm denominator | **Primary:** all test-period recorded hours ("per 24 h of test recording"). **Secondary:** test hours minus dropped windows | Primary follows the proposal's wording; secondary measures the detector when it could alarm |
| D4 | Run boundaries | Smoothing, episodes and the refractory period restart at every run; nothing carries across runs (A6) | Time between runs is unknown; recorded time is never treated as clock time. No seizure crosses a run boundary in SeizeIT2 |
| D5 | Many-to-many matches | SzCORE rule: an alarm overlapping several seizures detects each of them; a further alarm on an already-detected seizure is not a false alarm | Standard; comparable with published work. 4 seizure pairs overlap in SeizeIT2 (sub-055) |
| D6 | Aggregation | Per patient, then averaged across patients (mean, with patient-bootstrap 95% CI, 10,000 resamples, seed 0, as A5) | "One data point = one patient" |
| D7 | Cut-off rule | **False-alarm-rate cut-offs (A7), replacing Youden's J.** For each target r in {1, 2, 5} false alarms per 24 h: the **lowest** cut-off at which the postprocessed background gives **≤ r** false alarms per 24 h on the permitted data (table below) | Team decision (A6–A7). Reporting three targets side by side shows the trade-off without naming one number as acceptable (proposal) |
| D8 | SzCORE merge (90 s) and split (5 min) | **Kept, applied after postprocessing** (A6). Split pieces are scored as separate alarms | Frozen in A6. The merge cannot fire on real alarms, because accepted alarms in a run are at least 300 s apart; it stays so the step matches the frozen definition |
| D9 | Refractory start; average after a reset | Refractory runs 300 s from the **end of the previous accepted alarm episode** (A6). A suppressed episode does not restart it. The average restarts at each run start and after dropped windows (A6). **OPEN:** while fewer than 30 valid windows are available after a restart, is the average taken over those windows, or is there no score yet? Copy Edward's code | Details of Edward's `smooth30_refractory300`; the spec copies them rather than choosing |
| D10 | Which alarm count sets the cut-off | False alarms for the cut-off are counted **after merge and split** (§4 steps 2–5), exactly as on the test period. A 10-minute false episode therefore counts 2 for the cut-off and 2 on test, so the operating point matches what is reported | Sindhya, 2026-11-10; logged as a clarification in prereg.md §13 |
| D11 | Seizures straddling the test boundary (A3d; sub-060, sub-072 at 12 h / 24 h gaps, none at k=3, 6 h) | Not in the sensitivity denominator. An alarm overlapping the seizure's tail is **neither a detection nor a false alarm** | Frozen in A3d |

**Cut-off data (A7).** The test period is never used.

| Variant | Cut-off chosen on | Scores |
|---|---|---|
| Generic | training-fold patients' background windows, pooled over their recorded hours | generic |
| Personalized k = 1/3/5, background-only, other-patient | the test patient's P_k background windows, masked windows excluded | that variant's |
| Threshold-only | the test patient's P_k background windows, masked windows excluded | **generic** (only the cut-off changes) |

Notes: "false alarm" here means any alarm on background-only data, counted after merge and split (D10). For a short P_k (e.g. 5 h), the
limit can be below one alarm (1 per 24 h × 5 h = 0.2), so the cut-off becomes the lowest one with
**zero** alarms. Training-fold windows for the generic cut-off follow the frozen per-patient rule
(A8). Masked windows count as absent, so the 30 s average restarts after them (D2).

## 4. Pipeline

Per patient, per variant, per target r:

1. Window scores at 1 Hz (2 s windows, 1 s step); timestamp = window centre (D1a).
2. **Smooth (A6):** causal (trailing) moving average over 30 windows: the current window and the
   previous 29. It restarts at each run start and after dropped windows (D2, D9).
3. **Episodes (A6):** consecutive windows with smoothed score ≥ cut-off (D7) form an episode;
   dropped windows end an episode (D2). No minimum length (D1c).
4. **Refractory (A6):** each episode raises one alarm, unless it starts within 300 s after the end
   of the previous accepted episode in the same run (D9). A suppressed episode raises no alarm,
   so it can neither detect a seizure nor count as a false alarm.
5. **Merge and split (§2, D8):** merge alarms < 90 s apart, then split alarms longer than 5 min,
   never across runs (D4).
6. **Match (§2):** alarms (extent D1b) against seizures with the 30 s / 60 s tolerances; count
   detected seizures and false alarms (D5); straddling seizures per D11.
7. Per patient: sensitivity (primary and secondary, D2b) and false alarms per 24 h (primary and
   secondary, D3).
8. Aggregate across patients (D6).

## 5. Outputs (per patient × variant × target r)

`n_seizures, n_seizures_fully_dropped, n_detected, sensitivity, sensitivity_seen_only,
n_false_alarms, test_hours, usable_test_hours, fa_per_24h, fa_per_24h_usable, target_fa_per_24h,
cutoff, cutoff_source`

## 6. Toy timelines (unit tests in Week 4)

Times in seconds within one run. "Episodes" are the windows already at or above the cut-off after
smoothing (steps 2–3 done). §2 tolerances; 300 s refractory.

| # | Seizures | Episodes | Expected | Why |
|---|---|---|---|---|
| T1 | [100, 160] | [120, 130] | TP 1, FP 0 | plain overlap |
| T2 | [100, 160] | [200, 210] | TP 1, FP 0 | starts 40 s after offset, inside 60 s post tolerance |
| T3 | [100, 160] | [230, 240] | TP 0, FP 1 | 70 s after offset, outside tolerance |
| T4 | [100, 160] | [75, 80] | TP 1, FP 0 | ends 20 s before onset, inside 30 s pre tolerance |
| T5 | none | [500, 510], [550, 560] | FP 1 | second episode inside the refractory period |
| T6 | none | [500, 510], [900, 910] | FP 2 | second episode 400 s later, after the refractory period |
| T7 | [100, 160], [170, 230] | [150, 180] | TP 2, FP 0 | one alarm detects both seizures (D5) |
| T8 | [100, 160] | [100, 110] + dropped [110, 130] + [130, 150] | TP 1, FP 0 | dropped windows end the first episode; the second is suppressed; the first already detects the seizure |
| T9 | [100, 160] | none | TP 0, sensitivity 0 | missed seizure |
| T10 | run A ends at 1000 with episode [970, 1000]; run B starts with episode [0, 30] | — | FP 2 | refractory restarts at each run (D4) |
| T11 | [100, 160], entirely dropped | none | sensitivity 0 (primary); excluded (secondary) | D2b |
| T12 | none | [0, 600] | FP 2 | a 10-minute alarm is split into two 5-minute alarms (D8) |
| T13 | [200, 260] | [0, 10], [210, 230] | TP 0, FP 1 | the second episode is inside the refractory period, so it raises no alarm and the seizure is missed |
| T14 | none | [0, 100], [350, 360] | FP 1 | second episode starts 250 s after the first one ends; the refractory runs from episode end (D9) |
| T15 | [100, 160] | [0, 600] | TP 1, FP 1 | split into [0, 300], which detects the seizure, and [300, 600], which overlaps nothing |
| T16 | straddles the test start: [-135, 14] | [5, 10] | not in denominator, TP 0, FP 0 | alarm on the tail of a straddling seizure (D11) |

T13 is the cost of a refractory period: a false alarm shortly before a seizure can hide it.

## 7. History

| Date | Change | Why |
|---|---|---|
| 2026-11-01 | v1: D0–D7, Youden's J cut-off, SzCORE merge/split pending team | First specification |
| 2026-11-08 | v2: false-alarm-rate cut-offs at 1/2/5 per 24 h (D7); A6 postprocessing added (§4 steps 2–4); 30 s / 60 s tolerances confirmed; merge and split dropped (D8); D9 open for Edward; toy cases T5, T6, T8, T10 revised, T12–T14 added; D1a reason corrected (labels are "fully inside a seizure", not midpoint) | Amendment v1.1 A5–A7 draft, decided before any primary scoring |
| 2026-11-09 | v3: merge and split restored (D8), correcting v2, which dropped them against frozen A6; refractory start and average restart taken from A6 (D9); D10 and D11 added; T12 and T14 revised, T15–T16 added | Align with frozen v1.1, before any primary scoring |
| 2026-11-10 | v4: D10 settled: cut-off false alarms counted after merge and split, as on test | Sindhya's clarification (prereg.md §13), before any event metrics |
