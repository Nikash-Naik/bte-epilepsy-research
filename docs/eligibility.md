# Eligibility rule

> **Status:** choices confirmed with the team on 2026-10-26; they match the code behind
> `people_left.csv`. Evidence computed by `scripts/eligibility_sweep.py`.

## Seizure definition

A seizure is any row of an EEG `events.tsv` where `eventType` starts with `sz` (every
code in the `sz_*` family defined in `events.json`). `bckg` is background; `impd` is an
impedance check (artifact), dropped from windows but still counted as recorded time.

Check: this definition gives 883 seizures across 125 patients, median 3 per patient
(`src/annotations.py`), matching the proposal.

## Timeline

Runs are sorted by run number and laid end to end; time is cumulative **recorded** EEG
(sum of `recordingDuration`), never clock time, because the time between runs (device off)
is unknown and unmonitored. Every run counts, including the 2,455 seizure-free ones;
skipping them would shrink gaps and wrongly exclude patients.

Data checks (2026-10-24): run numbers have no gaps or duplicates for any patient; every
patient's runs start at 1; `recordingDuration` in `events.tsv` matches `RecordingDuration` in
the `_eeg.json` sidecar for every run; no seizure extends past the end of its run; 4 seizures
overlap the previous seizure of the same patient.

## Rule at k (gap g recorded hours)

A patient is eligible at k if:

1. they have at least k+1 seizures;
2. the personalization period is every run up to and including the run holding seizure k;
3. the test period is every later run, starting after ≥ g recorded hours following the
   last personalization-period seizure;
4. at least one seizure falls in the test period;
5. the electrode side (`EEGMontage`, in each run's `_eeg.json`) is the same in both periods.

## Ambiguities and choices

| Ambiguity | Readings tested | Choice and why |
|---|---|---|
| A1. Gap measured from | onset of seizure k / end of seizure k / end of the **last seizure in the personalization runs** / end of the run holding seizure k | **End of the last seizure in the personalization runs**, including masked seizures after seizure k. Seizures cluster; the gap must start after the latest known seizure activity so a test seizure cannot be a cluster-mate of seizures the model was near. It can only push the test start later, never add a patient. |
| A2. Test period starts | exactly at the gap mark (even mid-run) / at the next whole run after the gap | **Exact:** test start = max(end of the run holding seizure k, last personalization seizure end + gap). The proposal fixes a minimum gap, not a run boundary; starting at the next run discards eligible recorded time. |
| A3. Seizures between seizure k and the gap mark | in neither period (masked from training, not scored) | In neither period, as written. |
| A4. Seizure spanning two runs | moot: none found in the data | Moot. |
| A5. Electrode side | ignore / run of seizure k matches run of a test seizure / every run in both periods has one side | **Every run in both periods shares one `EEGMontage` value**, with `generalized` treated as its own montage. Per the README, generalized patients have two lateral channels (`BTEleft` + `BTEright`) instead of same-side + cross-head, so it is a different signal, not missing data. Excluding generalized patients instead would cut k=3 from 43 to 35. |

## Evidence: counts under every reading (targets 43 / 28 / 37 / 27)

| A1 anchor | A2 test start | k=1, 6 h | k=3, 6 h | k=5, 6 h | k=3, 12 h | k=3, 24 h | targets hit |
|---|---|---|---|---|---|---|---|
| last seizure in pers. runs (end) | exact | 72–73 | **43** | **28** | **37** | **27** | 4 / 4 |
| seizure k onset or end | exact | 74–75 | 43 | 28 | 37 | 28 | 3 / 4 |
| run end | exact | 70 | 42 | 26 | 35 | 25 | 0 / 4 |
| any | next whole run | 59–70 | 38–39 | 25–27 | 33–36 | 22–25 | 0 / 4 |

Side handling (A5) changes only the k=1 count (by 1), never the k≥3 counts.
Full table: `results/eligibility_sweep.csv`.

## Pilot pool

Pilot candidates = patients not eligible at k=1 (6 h gap) who have ≥ 1 seizure.

- Under the agreed rule (k=1 eligible: 72): **53** patients (every patient has ≥ 1 seizure).
- Never eligible at k=1 under **any** of the 24 readings: **50** patients (a subset of the 53).

**Choice: the 53-patient pool** (`results/pilot_patients.csv`, from `scripts/make_pilot_list.py`).
The team confirmed the eligibility rule, and under that rule these 53 are never eligible at any
k, so all are safe; using all of them gives the probe the most patients. Montages: 24 left,
23 right, 4 generalized, 2 switch between left and right.

## Dataset notes for the team

- The README reports 886 seizures; the annotation files contain 883 (matching the proposal).
- The README says the device samples at 250 Hz; every EDF header and `_eeg.json` says 256 Hz.
- Generalized-montage pilot patients (e.g. 067, 016) have a different second channel, which
  matters for any model that pools patients across montages.
