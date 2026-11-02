# Decision log: strongest model (CBraMod + linear probe)

One entry per decision: what was decided, the options considered, why, and its status.
Earlier decisions are recorded where they were made: eligibility (`docs/eligibility.md`),
day-3 model choice (`results/day3_rule.json`, `results/smoke.json`), event scoring
(`docs/event_scorer_spec.md`).

---

## W2-1. Can other patients' test periods train a generic model?

- **Date:** 2026-11-01 · **Status:** OPEN, team call
- **Question:** the proposal says "no test-period window enters any training". Strict: no
  patient's test-period windows train any model. Per-patient: a patient's own test period never
  trains their own models, but may train generic models for patients in other folds.
- **Handling:** both are supported by one switch (`--strict-test-periods`) in
  `scripts/train_generic_strong.py`. Strict filters test-period windows using `periods_k.csv`.
  Note from Tanishq: `background_subsample/` was drawn from whole recordings, so it includes
  test-period windows; strict mode filters them at train time.

## W2-2. What "retrain the probe" means for personalization

- **Date:** 2026-11-01 · **Decided by:** Nikash · **Status:** DECIDED
- **Options:** (a) refit the probe from scratch on generic data plus the patient's data;
  (b) start from the patient's generic probe and continue training on generic data plus the
  patient's data.
- **Decision:** (b), continue training from the generic probe.
- **Why:** the proposal asks for a learning rate and a number of epochs chosen by simulation;
  those only have meaning when the probe is updated step by step from a starting point. It also
  matches the proposal's EEGNet counterpart ("last layer is fine-tuned"). A from-scratch refit
  with a standard solver has no learning rate or epochs.
- **Implementation consequence:** the generic probe is fitted exactly as in the day-3 check
  (StandardScaler + logistic regression, class-balanced, C = 1) and saved as plain numbers, so
  personalization can start from it.

## W2-3. How the learning-rate/epoch simulation avoids the test patient

- **Date:** 2026-11-01 · **Decided by:** Nikash · **Status:** DECIDED
- **Problem:** to choose settings for a patient in fold f, personalization is rehearsed on
  patients from the other folds. Each rehearsal patient needs a generic model that has not seen
  them, but their fold's main generic model was trained partly on fold f, which contains the
  test patient.
- **Options:** (a) nested: for rehearsal, train extra generic probes on the 3 folds that exclude
  both fold f and the rehearsal patient's fold (10 extra probes, one per pair of folds); (b) reuse the 5 main generic
  probes and accept the small leak.
- **Decision:** (a), nested.
- **Why:** the proposal says settings are chosen "never on the test patient"; nesting fully
  satisfies that, and on saved embeddings the extra probes cost seconds.

## W2-4. Which CBraMod embeddings to compute now

- **Date:** 2026-11-01 · **Decided by:** Nikash · **Status:** DECIDED
- **Options:** every window of every patient (~41.5 M windows, ~66 GB as float16) or only what
  generic training needs now.
- **Decision:** now, embed only the fixed 10:1 `background_subsample/` windows (all seizure
  windows + 10 background per seizure window, ~556 k windows, all 125 patients). The full set
  for the 72 k=1-eligible patients is computed later, when personalization runs after the freeze,
  with a storage plan agreed with the team.
- **Why:** generic training uses only the subsample; scoring the 43 must wait for the freeze; the
  full set does not fit free Google Drive storage.

## W2-5. Window source

- **Date:** 2026-11-01 · **Status:** AGREED with Tanishq, export pending
- **Decision:** one shared window set. Tanishq exports raw windows from OpenNeuro matching
  `SeizeIT2/features/` row for row: filtered 0.5–40 Hz + 50 Hz notch at 256 Hz per run, each whole
  run resampled to 200 Hz before windowing, 2 s / 1 s step, label 1 = fully inside a seizure,
  0 = no overlap, partly overlapping windows dropped; windows touching `impd`, flat or saturated
  dropped. One `.npz` per patient with `X` (n × 2 × 400, float32), `run`, `start_s`, `label`,
  `ch_names`.
- **Why:** both models must see identical windows, labels and drops, or differences between
  them could come from the data rather than the models.
- **Verified 2026-11-01:** `src/official_windows.py` reproduces Tanishq's reference count for
  sub-001 exactly (375,899 windows, 317 seizure windows) when flat and saturation are tested on
  the unfiltered signal. It is a stand-in for testing; Tanishq's export is the official set.
- **Note:** the day-3 check used `src/windows.py`, which differs (midpoint labels, a placeholder
  saturation rule). That was a pilot; `src/windows.py` is kept unchanged as its record.
