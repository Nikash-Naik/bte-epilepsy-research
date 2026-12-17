# Edward's exploratory follow-up analyses

Handoff assembled 2026-12-17 from the original analysis archives. All analyses here are exploratory/post hoc, not confirmatory. The preregistered primary result is unchanged. Original files are preserved byte-for-byte. Historical protocol text, command logs, manifests and output files are included; preparation/approval dates not independently documented must not be inferred from ZIP timestamps. Original held-out and smooth protocol copies are verified against the full-run manifests; run identifiers date the executions, not an external preregistration or independent mentor approval.

| Analysis | Code and results | Reproduction |
|---|---|---|
| Figure 7 threshold sweep | `figure7_sweep/` | Follow `README_reproduction.md`; saved sweep enables summary reproduction without raw predictions. |
| Three-way threshold comparison | `three_way/` | Follow `README.md`; uses same saved patient sweep. |
| Original held-out calibration | `heldout/code/`, `heldout/results/` | Follow code README and protocol; external features, subsamples and reference scores required. |
| Table H1 paired cohort changes | `cohort_size_paired/` | `python analyze_cohort_sizes.py --root <repo>/seizeit2_personalization --out <new-output>`; `table_h1.csv` extracted from original `cohort_audit.json`. |
| Smooth calibration and duration follow-up | `smooth_calibration/code/`, `smooth_calibration/results/` | Follow code README and protocol; external inputs as above. |

`archive_provenance.json` maps original archive members to their SHA-256 and committed paths. `CHECKSUM_RECONCILIATION.md` documents the score gzip discrepancy and team sign-off without rewriting the historical evidence. The original held-out execution identifier is `full_20261211T225026667072Z`; smooth follow-up `full_20261216T221451719305Z`. Do not run the full analyses against the current main indiscriminately: use the original repository snapshot/verified input hashes as documented in the manifests and original READMEs. Code and results have been packaged, not rerun in this handoff.

Data governance: this handoff includes derived patient-level metrics, anonymized IDs, and frozen reference metadata already used by the team. No raw EEG, feature parquet files, or full raw prediction file. Keep within the authorized team repository and confirm dataset redistribution permissions before public release. Historical manifests may contain environment-specific paths; these are retained as provenance.
