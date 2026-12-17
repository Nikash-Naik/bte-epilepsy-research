# Figure 7: three-anchor sweep and confidence intervals

`run_anchored.py` is the unchanged driver from the Dec 1 three-anchor analysis. It calls `Figure7_Threshold_Sweep/sweep.py::summarize` to produce `curve_points.csv` and `shared_budget_comparisons.csv` (the latter includes confidence intervals). The frozen package's own main entry point is the older target-2-only analysis; do not run that entry point for the three-anchor results.

Install numpy, pandas, numba, and matplotlib. To regenerate the summary CSVs and bootstrap intervals directly from the supplied saved patient-level sweep (no raw predictions needed), use the newly added convenience wrapper:

```sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python reproduce_summaries.py --out regenerated_summaries
```

For the full event-level sweep, use the original driver (the raw prediction file is not included):

```sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u run_anchored.py --package Figure7_Threshold_Sweep --scores /path/to/scores_primary_k3_g6.csv.gz --audit audit --out regenerated_sweep
```

The original input used in the run has SHA-256 `a78d2a65fd9029fc2ca06a602517c4948d030cfa645eca326464f952014da8ec`, different from the original pinned SHA-256. This discrepancy remains unresolved, despite the recorded numerical audit and exact historical event-count replay. The driver requires the provided audit summary to match the input hash. The included historical `audit/audit_scores.py` is the original environment-specific audit script (hard-coded /mnt/data paths), not needed to regenerate summaries. No raw predictions are distributed in this package. See manifest and logs for details.

Grid: original patient/fold-specific thresholds for calibration targets 1, 2 and 5 FA/24 recorded hours; a common additive logit shift per anchor across the cohort (-12 through +12, step 0.1, plus endpoints 0 and 1.000001; 243 settings per anchor, 729 total per calibrated policy). Zero shift uses the original threshold exactly. At each shared budget b, select maximum patient-mean sensitivity separately per model subject to patient-mean FAR <= b (tie: lower FAR), and flag as matched if absolute achieved FAR gap <= min(0.25, 0.1*b). No interpolation.

Bootstrap: NumPy default_rng(0), 10,000 paired patient-level resamples of 43 patients with replacement via multinomial weights. Reselect each model's best under-budget setting in each replicate and use 2.5th and 97.5th percentiles for the sensitivity contrast. Intervals are shared-budget contrasts, not conditioned on matching in each bootstrap replicate. This is retrospective and exploratory, not prospective calibration.
