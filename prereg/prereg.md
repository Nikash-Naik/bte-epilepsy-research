# Preregistered protocol (SUPERSEDED DRAFT)

> **Status:** superseded. The frozen protocol is `seizeit2_personalization/prereg.md` (tag
> `prereg-v1.0`, 2026-11-02). Where the two differ, the frozen protocol applies. Kept only for
> section 2, the record of how CBraMod was chosen, which the frozen protocol does not include.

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

## 2. Strongest model (chosen by the day-3 rule, 2026-10-27)

**2.1 Model.** CBraMod (`braindecode/cbramod-pretrained`, braindecode 1.8.1), kept frozen, with
a linear probe on its 800-dimensional window embeddings. It is secondary to the feature model
(LightGBM) and never replaces it.

**2.2 How it was chosen.** The proposal names no specific foundation model. Screened in
braindecode 1.8.1: CBraMod accepts the two behind-the-ear channels without channel names; BIOT,
LaBraM, EEGPT and SignalJEPA require named scalp channels; EEGDINO loads only by mapping our
channels onto scalp-electrode slots; CodeBrain and LUNA weights could not be used
(`results/smoke.json`). CBraMod failed the smoke test's class-separation screen; proceeding to
the probe was declared in commit `53f25af` before the probe ran. Rule (`results/day3_rule.json`,
commit `b4e098f`): median per-patient AUROC on 8 held-out pilot patients ≥ 0.70, otherwise
EEGNet. Result: 0.781 (`results/day3_check.json`, commit `7ddbc0a`). All day-3 patients are from
`results/pilot_patients.csv` (never eligible at k=1).

**2.3 Input.** The shared 2 s / 1 s-hop windows (0.5–40 Hz band-pass, 50 Hz notch; `impd`, flat
and saturated windows dropped), resampled 256 → 200 Hz and divided by 100 (units of 100 µV).

**2.4 Personalization.** Probe only; the encoder is never updated. The personalized probe starts
from the patient's generic probe and continues training on generic plus patient data
(`docs/decisions.md` W2-2). Learning rate and epochs are chosen by simulated personalization on
training-fold patients, using nested generic probes that exclude the test fold (W2-3). [To be
completed: the learning-rate and epoch grid.]
