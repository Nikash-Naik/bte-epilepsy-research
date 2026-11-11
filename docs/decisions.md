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

## W2-6. Which patients the settings rehearsal may score

- **Date:** 2026-11-01 · **Status:** OPEN, team call (blocks the real simulation)
- **Conflict in the proposal:** settings are "chosen by simulated personalization on training-fold
  patients", but the rule table says the test period is "never used for training, tuning, weights
  or cut-offs", and settings must be frozen "before any score is computed for the 43 primary
  patients". A rehearsal on primary patients would score their test periods, before the freeze
  that is supposed to contain its result.
- **Options:** (a) rehearse only on Group B (eligible at k=1 but not k=3), from other folds, at
  k=1; it can run before the freeze and keeps the 43 unscored, but tunes at k=1 for use at k=3 and
  k=5, on 29 patients at most, and Group B is scored in the k=1 curve. (b) rehearse on all eligible
  patients from other folds, including the 43; closest to "training-fold patients", but conflicts
  with the rules quoted above.
- **Recommendation:** (a). `scripts/personalize_strong.py simulate` currently implements (b) behind
  the freeze tag and must be changed if (a) is chosen.

## W2-7. One setting per fold or one overall

- **Date:** 2026-11-01 · **Status:** OPEN, team call
- **Conflict in the proposal:** "the same w for every test patient" versus settings chosen "never
  on the test patient". One value overall would be tuned partly on each test patient.
- **Current code:** one setting per test fold, so patients in a fold share a setting and no setting
  is tuned on its own test patients. Folds may end up with different settings.

## W2-8. Learning-rate and epoch grid

- **Date:** 2026-11-01 · **Status:** PROPOSED, not yet decided
- **Proposal in code:** learning rate {0.0001, 0.001, 0.01}, epochs {1, 5}, with the proposal's
  weight grid {1, 5, 10, 20}: 24 settings. The proposal gives no learning-rate or epoch values.
- **Note:** Edward's LightGBM pilot kept patient weight 1. The rule table still selects w by
  simulation for every model, so the grid is kept here; confirm with the team.

## W2-9. Known gaps in the personalization code

- **Date:** 2026-11-01 · **Status:** OPEN
- Generalized-montage patients are treated as their own side, so their donors are also generalized;
  the team's channel-2 decision is still pending.
- Event-metric thresholds (Youden's J on the personalization period, scorer spec D7) are not computed yet.
- Fits run on CPU. Full-scale run time has not been measured.

## W2-10. Effects of the frozen protocol (prereg v1.0, tag `prereg-v1.0`, 2026-11-02)

- **Settled by the freeze:** w = 1, replacing the grid (section 6), so W2-8 now covers only learning
  rate and epochs. Folds are `splits_exact/folds.csv` with columns `patient_id, fold`. Tuning never
  uses the patient it is applied to (section 10, check 5), which supports one setting per test fold
  (W2-7).
- **Changed in code:** the weight grid is now w = 1; both scripts read `patient_id`; primary scoring
  needs the tag and `--gates-cleared`, because section 14 forbids scoring until the audit gates and
  external timestamp are resolved.
- **Not yet conforming:** donors must come from `splits_exact/donors.csv` (section 6, RNG seeded by
  (s, patient_id, k)). `personalize.choose_donor` uses a different rule, so `run` must read that
  file once available. Periods should be checked against `splits_exact/periods_k.csv`.
- **Still open:** W2-1. Section 6 says generic data is all seizure windows of training-fold patients,
  while section 10 check 2 says no test-period window appears in "any training set". W2-6. Section 6
  still says tune on training-fold patients and also never on test periods.
- **To raise with Sindhya:** section 2 says the repository holds no scores, but
  `results/day3_check.json` and `results/smoke.json` are committed and hold pilot AUROC values; probe
  files in `generic_strong/` may also count as derived data. Section 7 does not name CBraMod.
- **For `logs/access_log.md` (section 14):** on 2026-11-01, sub-001 (primary) EEG was downloaded,
  its windows counted, and its embeddings used as training data for throwaway test probes. Those
  probes used made-up folds and were scored only on non-primary patients. No sub-001 window was
  scored and no primary AUROC was computed. sub-001 could also have been drawn as a donor in that test.

## W2-11. Strongest-model code aligned with frozen v1.1 (tag `prereg-v1.1`, 2026-11-08)

- **Date:** 2026-11-09 · **Status:** code updated; the two OPEN items were settled in W2-12
- **Now read from `splits_exact/`:** eligibility and periods (`periods_k.csv`), donors (`donors.csv`), folds. W2-10's
  "not yet conforming" items are closed. `src/eligibility.py` agrees with `periods_k.csv` on all 143 eligible 6 h
  (patient, k) rows.
- **Weights corrected to v1.0 section 6 as implemented by the team:** the patient's windows total w times the generic
  total (half background, half seizure). The earlier code scaled them by the patient's window count, so a patient
  counted far less than the frozen rule requires.
- **Also applied:** earliest-onset assignment of shared seizure windows (A3c); masking margin stays within the seizure's
  run; test windows stop at the frozen test end, with the 1e-6 s boundary tolerance (A3); per-patient generic rule (A8),
  so the personalization script no longer has a strict option.
- **Output:** one row per test window with `generic, personalized, background_only, other_patient_s0, other_patient_s1`,
  the input of `score_primary.py`. `merge` also writes `scores_variants.parquet`. Configurations mirror
  `run_week3.sh` (`--k`, `--gap`, `--test-k`). Fitted probes are saved so event-metric cut-offs on P_k need no refit.
- **Rehearsal sealed as in A4b:** only the chosen settings and the table's SHA-256 are shown. Its gains stay unread until
  primary scoring is complete. On the analysis patients it is fixed at k=3, 6 h.
- **Guard:** the primary 43 need `--freeze-tag prereg-v1.1` and `--gates-cleared` (A15). Default is pilot patients only.
- **OPEN, team call:** does the A4b search over w {1, 5, 10, 20} apply to the probe? A4b describes LightGBM, while the
  proposal says the probe's settings come "from the same simulation". `simulate` requires `--w-grid`, so the choice is
  explicit. The learning-rate and epoch grid is still unapproved (W2-8).
- **Checked on made-up embeddings only** (real annotation timings, 29 pilot patients, 8 dimensions, CPU): generic probes
  pass `check_generic_runs.py --mode per-patient`; simulate, run, resume and merge work; `score_primary.py` accepts the
  output. Not checked: real embeddings, GPU, full-size run time.

## W2-12. Team rulings on the strongest model (Sindhya, Slack 2026-11-10, logged in prereg.md §13)

- **Date:** 2026-11-10 · **Status:** applied in code and spec; not yet run on real embeddings
- **w:** no w grid for CBraMod. Each fold uses its A4b w from the sealed LightGBM selection
  (`validation/w_selection_v1.1.json`, w = 1 in all five folds). `simulate` reads that file and refuses an unsealed
  one; `--w-grid` is removed. Closes the first W2-11 OPEN item.
- **Learning rate and epochs:** grid {0.0001, 0.001, 0.01} x {1, 5} approved, chosen per fold by the nested sealed
  rehearsal: highest mean AUROC gain at k=3, ties to the smaller learning rate, then fewer epochs. Closes W2-8 and the
  second W2-11 OPEN item.
- **Event cut-offs (spec D10):** false alarms for the cut-off are counted after merge and split, as on the test period.
  Spec v4.
- **Still open:** spec D9 (averaging with fewer than 30 windows after a restart) is Edward's call from his code.
- **Next gate:** rerun the CBraMod generic probes without `--strict-test-periods` and send `consumed_windows.csv.gz`
  for the leak check.

