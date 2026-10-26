# Preregistered protocol (DRAFT)

> **Status:** draft. Final only when the team commits it together with `folds.csv` and
> `periods_k.csv` and tags the commit (proposal, Step 5 row 4). Any change after a test period
> is scored is labelled exploratory.

## 1. Eligibility definitions (agreed 2026-10-26)

Reference implementation: `src/eligibility.py` (`Reading()` defaults); team count in `people_left.csv`.

**1.1 Seizure.** Any `events.tsv` row whose `eventType` starts with `sz`.

**1.2 Time axis.** Each patient's runs are sorted by run number and laid end to end; time is
cumulative recorded EEG (sum of `recordingDuration` over every run, seizure-free runs
included). Clock time between runs is never used.

**1.3 Gap anchor.** The gap is measured from the **end of the last seizure in the
personalization period**, i.e. the last seizure in any run up to and including the run
holding seizure k, masked seizures included.

**1.4 Test start.** The test period starts at
`max(end of the run holding seizure k, end of last personalization seizure + gap)`,
even if that falls mid-run. Gap = 6 h (primary), 12 h and 24 h (sensitivity).

**1.5 Montage.** `EEGMontage` takes the values `left`, `right`, `generalized`. Generalized is
its own montage (two lateral channels, `BTEleft` + `BTEright`). Every run in the
personalization period and every test run must share one montage value.

**1.6 Inclusion at k.** At least k+1 seizures, ≥ 1 seizure starting in the test period, and 1.5.

**Resulting counts:** k=1: 72; k=3: **43**; k=5: 28; k=3 at 12 h: 37; k=3 at 24 h: 27.
