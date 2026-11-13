# PR #11: A6/A7 production validation — follow-up review candidate

**Status:** Candidate implementation against *frozen* `prereg-v1.1`, not yet approved for protected event scoring. **No T_k data were loaded or evaluated here.**

## Technical updates

1. **Exact A7 search accelerated:** `src/threshold_calibration.py` enumerates every score-induced cutoff, ascending, with a compiled Numba count of the actual D9→A6 pipeline; it stops a candidate early only after its false-alarm count is already above *every outstanding target*. It does **not** binary-search a nonmonotonic quantity and does not use an approximate threshold grid. The chosen thresholds are independently recounted using `alarms_from_smoothed` before emission.
2. **Validated equality:** 16 deterministic fast-vs-Python exhaustive scenarios, including split/refractory cases, and the original four calibration cases. Refractory makes the FA count nonmonotonic: fixed-seed reproducible test includes an increase in alarm count as cutoff rises.
3. **SzCORE zero-overlap correction:** interval *touching* at the tolerance boundary is not positive-duration overlap. One new boundary test. The remaining frozen T1–T16 cases pass.
4. **P_k exporter:** `scripts/export_pk_generic_scores.py` invokes the project's existing frozen `seizeit2_personalization/code/personalize.py` directly to preserve its 5-fold generic training rule, montage feature, feature transforms and `patient_data` P_k seizure masking. It exports only **label-0 P_k background** and checks every row is strictly earlier than T_k. It writes a hash manifest; it does not load or score T_k. It needs the actual full features, background subsamples, exact recordings/seizures, splits and original official score metadata on the user's machine. All exported probabilities must be held privately because the project's data license is unsettled.
5. **A7 cutoff exporter:** `scripts/calibrate_pk_generic.py` validates a separately audited calibration-hours CSV with a recorded-time and mask provenance hash; it then calibrates P_k thresholds and emits CSV/manifest. **It intentionally refuses to infer recorded hours from overlapping score rows.**
6. **EPFL comparison harness:** `tests/test_timescoring_parity.py` imports `timescoring==0.0.7` and checks T1–T6, T8–T9 and T12–T15, where SzCORE and v4 rules coincide. Not compared: T7 (reference event merging), T10 (independent runs), T11 (fully dropped) or T16 (straddling exclusion). **The external reference is not installed here; this harness is not counted as a successful comparison until it runs on the user's Mac.**

## Performance observation

Synthetic traces only (not EEG, not final validation). Numba exact scan with independent recount, this container: 100,000 1-Hz scored windows in approximately 1.2 s (includes first JIT warmup); 300,000 windows approximately 2.7 s. Runtime can differ substantially on other scores, patient lengths and hardware. No production claim until benchmarked on actual *permitted P_k* data.

## Remaining approval gates

- [ ] Install `timescoring==0.0.7` in isolated Mac test environment, execute the reference test, document deviations.
- [ ] Compare the final scorer to independent A6 implementation or a manual reviewer for run boundaries, >300 s splits, seizure straddling, D2b/D3.
- [ ] Confirm the `nextafter` cutoff convention and `cutoff>1` sentinel; default code **rejects** >1 without explicit opt-in.
- [ ] Audit permitted P_k and training-fold background **recorded hours**, masks and QC gaps; provide `patient_id,calibration_hours,hours_source,audited_mask_sha256` CSV for P_k.
- [ ] Resolve whether generic training-fold calibration should score **all valid training-fold background** or the *fixed 10:1 training subsample*; 10:1 subsampling destroys full background time continuity. Do not silently equate sampled windows with recording hours.
- [ ] Independently validate that exporting the generic model reproduces original Week 3 training fold, LightGBM environment, montage and predictions without any test-period training/tuning leak.
- [ ] Integrate the official generic training-fold calibration and variant-specific P_k calibration (not yet exported) using the approved rules.
- [ ] After protocol/team approval **and explicit authorization**, use existing frozen `scores_variants.parquet` to produce protected threshold-only *event* metrics, recording patient-level outputs and hash provenance. Do not rerun or tune on protected T_k test labels.

**Do not merge the draft PR or report final event results before these gates are met.**
