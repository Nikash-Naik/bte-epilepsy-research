# Clinical value of threshold-only calibration — post hoc reanalysis

## Question
Does patient-specific threshold calibration account for the event-sensitivity improvement over the generic detector, and what incremental improvement remains after retraining on three annotated seizures?

## Data and method
Use the saved Dec 1 three-anchor patient-level sweep (43 patients, 451 test seizures, 275,372 rows). No raw predictions are regenerated, no models refitted, and no thresholds are optimized per patient using their individual test outcomes. Patient-mean sensitivity and FAR (24 × false alarms / total recorded test hours) are computed with equal patient weights. At each budget (0.25, 0.5, 1, 2, 5, 10 FA/24 recorded hours), select each policy's highest mean sensitivity under the cap; ties favor lower FAR and then higher grid index, as in the original analysis. P and T use their original three-anchor calibrated-shift grids (729 settings); G_fold uses the same approach with fold-calibrated generic thresholds. G_shared is a second comparator using the original 406-point common-threshold grid (one numerical cut-off across all patients). P and T are held fixed across both comparator definitions. This produces a coherent three-way comparison, not a mix of different personalized operating points. Matched flags use |FAR1 - FAR2| <= min(0.25, 0.1 × budget), with no interpolation. Shared-budget contrasts that fail this criterion must not be described as matched-rate comparisons.

Use 10,000 paired patient-level multinomial bootstrap resamples (NumPy default_rng seed 0), reselecting each policy's operating point in every replicate. Percentile 95% CIs describe shared-budget contrasts; they are not conditional on the achieved-rate matching criterion. No multiplicity adjustment. Contrasts are exploratory, and bootstrap does not refit the models. Differences add algebraically at the point-estimate and replicate levels, but this is not a causal decomposition.

## Key findings
Using G_shared, T−G is +2.7 to +7.7 pp and P−T +3.7 to +10.1 pp. At budget 1 the T−G difference is +6.4 pp (95% CI +1.3 to +12.4) but the achieved-rate matching criterion fails (0.854 vs 0.981); the P−T difference is +3.7 pp (−4.5 to +13.5), matched. At budget 5, all three pairwise comparisons match: G 31.8% (FAR 4.785), T 34.5% (4.668), P 43.8% (4.804). T−G +2.7 pp (−5.1 to +12.0); P−T +9.3 pp (−0.5 to +24.7); P−G +12.0 pp (+3.6 to +26.8). With G_fold, T−G ranges +3.4 to +6.4 pp; matching succeeds at four of six budgets. The original claim that most improvement comes from threshold-only does not hold uniformly under consistent operating-point selection. Earlier common-threshold P−G results (13–20 pp) use a DIFFERENT P policy and must not be subtracted from calibrated-shift P−T results.

Threshold-only uses no target-patient seizure examples for fitting, but calibration uses annotated seizure-free background from the original personalization period. This is not proof of annotation-free deployment. All operating-point selection here is retrospective on test data. Clinical value requires pre-test calibration validation. The source prediction-file checksum mismatch from the Dec 1 sweep remains unresolved (see source_manifest.json); these derived comparisons inherit that limitation. We validated stored event counts/rates and 12 prior contrasts plus six shared-generic operating points, not the raw-prediction sweep itself.

## Reproduce
```sh
pip install numpy pandas
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python analyze.py --input patient_sweep.csv.gz --reference original_shared_budget_comparisons.csv --out reproduced
```

Outputs: `three_way_contrasts.csv` (30 contrasts: three for fold-calibrated G and two supplementary common-cutoff G contrasts; P−T shared), `selected_operating_points.csv` (24 selections), `validation.json`.
