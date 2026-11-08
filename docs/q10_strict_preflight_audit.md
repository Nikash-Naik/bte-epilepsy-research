# Q10 LightGBM Strict-Exclusion Preflight Audit

**Status:** Read-only validation completed; model fitting pending team authorization.

## Summary

The five-fold generic LightGBM preflight was evaluated using the frozen SeizeIT2 splits, official feature tables, fixed background subsamples, and provisional strict test-period exclusion.

All four validation checks passed:

- G1: Patient-fold isolation
- G2: Training-window coverage
- G3: Recording boundaries
- G4: Test-period exclusion

## Strict-Exclusion Retention

| Window type | Original uses | Retained uses | Retention |
|---|---:|---:|---:|
| Seizure | 202,048 | 85,572 | 42.4% |
| Background | 1,997,588 | 870,136 | 43.6% |
| Total | 2,199,636 | 955,708 | 43.4% |

Totals represent five-fold training-window uses, not unique windows.

## Recording-Specific Montage Verification

The BIDS-derived recording metadata was independently compared with the team's `run_durations.csv`.

- 2,850 recordings across 125 patients matched.
- No missing or extra recordings.
- Zero montage mismatches.
- Zero recording-duration discrepancies.
- `sub-069` and `sub-070` were independently confirmed as mixed-montage patients.

The proposed generic-loader correction assigns montage by recording rather than assuming one montage per patient.

## Validation Scope

These results concern candidate training-window selection only. No LightGBM models were fitted and no protected primary outcomes were scored.

The final `consumed_windows.csv.gz` must be generated after approval of the training rule, montage implementation, and applicable protocol and access gates.

**Prepared by:** Edward Dong
