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
```

The printed SHA-256 values must match `prereg.md` Section 14.
