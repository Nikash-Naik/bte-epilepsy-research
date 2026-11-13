# SeizeIT2 time-ordered personalization study

Code, frozen protocol and split lists only. No EEG, derived features or scores.

| Path | What it is |
|---|---|
| `prereg.md` | Frozen protocol v1.0 (tag `prereg-v1.0`) |
| `logs/access_log.md` | Append-only access log (part of the protocol) |
| `protocol/pilot/pilot.json` | Week-1 pilot summary (29 Group B patients, k=1) |
| `splits_exact/` | Frozen `folds.csv`, `periods_k.csv`, `donors.csv` (hashes in `prereg.md` Section 14) |
| `code/make_folds.py` | Generates `splits_exact/` |
| `code/seizeit2_protocol.py` | Period, gap, montage and eligibility rules |
| `code/leak_checks.py` | Leak checks 1-8 for fit manifests |
| `code/check_generic_runs.py` | Leak check for generic-model runs from their consumed-window manifest (fold isolation, run bounds, test-period rule) |
| `code/score_primary.py` | Week 3: per-patient AUROC/AUPRC gains, paired t-test, patient bootstrap CI, `primary.json`; refuses primary-43 patients without `--allow-primary --prereg-tag` |
| `code/plot_per_patient.py` | Per-patient paired figure (generic vs personalized, gains with mean, CI, median) from `score_primary.py` output |
| `code/select_w.py` | Nested, sealed choice of patient weight w per outer fold from the rehearsal table (amendment A4b) |
| `code/audit_feature_windows.py` | Checks every feature window's position and label against the seizure annotations (no feature values read) |
| `code/personalize.py` | LightGBM personalization (v1.0 Section 6): `pilot` and `score` modes (pilot patients only unless a prereg tag is given) and `rehearsal` mode (A4b; needs the v1.1 tag; writes sealed table) |
| `code/run_week3.sh` | Week 3 end to end after the v1.1 tag: sealed w rehearsal, scores for all 8 configurations, generic leak checks, statistics, figures |
| `code/plot_curves.py` | k-curve and gap-sensitivity figures (mean gain with 95% CI for personalized and both controls) |
| `code/score_generic_trainfolds.py` | Generic-model scores on training-fold patients' full recordings (A7 generic cut-off data) |
| `code/compare_runs.py` | Reproducibility check between two complete result folders |
| `code/final_leak_check.py` | Final leak check across all outputs (validation/leak_check.txt) |
| `code/validate_exact_leakage.py` | Annotation-level split/donor audit on real data |
| `code/audit_ready.py` | Eligibility counts and pilot/primary overlap check |
| `code/extract_seizures.py` | Builds `data_summary/seizures.csv` from `events.tsv` |
| `code/compare_eligibility.py` | Compares `periods_k.csv` with `people_left.csv` |
| `code/tests/` | Synthetic leak-injection tests and boundary tests |

## Reproduce the frozen splits

`data_summary/` is not committed (licence unresolved). It needs `recordings_exact.csv`
(`patient_id, run, duration_s, montage`; durations are the unrounded `RecordingDuration`
from `_eeg.json`) and `seizures.csv` (from `code/extract_seizures.py`), plus Tanishq's
`people_left.csv`. From this folder:

```
cd code && python make_folds.py --recordings ../data_summary/recordings_exact.csv \
    --seizures ../data_summary/seizures.csv --out ../splits_exact/
cd .. && python code/validate_exact_leakage.py
python code/audit_ready.py
python code/tests/test_protocol_boundaries.py
python code/tests/test_pipeline.py
python code/tests/test_check_generic_runs.py
python code/tests/test_select_w.py
python code/tests/test_score_primary.py   # needs scipy + scikit-learn
```

The printed SHA-256 values must match `prereg.md` Section 14.

## Score the pilot (Edward's exported predictions)

```
python code/score_primary.py --scores <pilot_predictions.csv.gz> --reference generic     --variants k1 background_only --confirmatory k1 --k 1 --gap 6     --recordings data_summary/recordings_exact.csv --splits splits_exact     --label "exploratory pilot, Group B" --out pilot_primary.json
```

Rename the score columns to match `--reference/--variants` if needed. Primary scoring (k=3) uses
`--variants k3 ... --confirmatory k3 --k 3 --gap 6 --allow-primary --prereg-tag prereg-v1.1`
and is run only after every Section 14 gate is cleared.
