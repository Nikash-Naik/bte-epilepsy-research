# SeizeIT2 — Exploratory Cohort-Size / Baseline-Dependence Analysis

**Status:** Exploratory, post-primary analysis. Read-only reanalysis of existing v1.2-CS outputs; **no retraining**. Prepared from user-provided `bte-epilepsy-research-main (7).zip` (archived 2026-11-18).

## Study inputs and checks

- SeizeIT2 k=3 / six recorded-hour gap, original 43 primary patients, identical test periods for all training-cohort sizes.
- Nested random generic training subsets: 10, 25, 50 patients, 5 draws each; original 100-person models reused from v1.1 with one fit.
- Original LightGBM parameters and patient weight w=1 were held fixed (not retuned for cohort size); background-only models retrained per subset.
- Audited **15 subset CSVs (645 patient-draw records)** plus the original 43-patient primary output: total 688 records. All 43 patients appear in all cohort sizes and draws. All 75 training-subset lists are nested by draw/fold; verified none includes a patient from the corresponding held-out fold. All values reproduce the supplied `cs_summary.csv` within numerical precision.
- Inferential summaries below resample the **43 patients**, not the 5 draws as independent observations. Each patient's value at n<100 is first averaged over the 5 draws. Bootstrap 10,000 patient-resamples (seed 20261123), percentile 95% CIs. This does **not fully propagate variability over possible training-subset draws**.

## Main results

| Generic training patients | Mean generic AUROC | Mean personalized AUROC | Mean background-only AUROC | Personalized – generic | Personalized – background-only |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.7643 | 0.8403 | 0.7908 | +0.0759 | +0.0495 |
| 25 | 0.7828 | 0.8426 | 0.8094 | +0.0598 | +0.0332 |
| 50 | 0.7989 | 0.8461 | 0.8174 | +0.0472 | +0.0288 |
| 100 | 0.8166 | 0.8498 | 0.8247 | +0.0331 | +0.0251 |

Paired 100-minus-10 within-patient changes (95% exploratory bootstrap CI):

| Quantity | Mean paired change | 95% CI | Patients increasing / decreasing |
|---|---:|---:|---:|
| Generic AUROC | +0.0523 | [+0.0336, +0.0709] | 37 / 6 |
| Personalized AUROC | +0.0095 | [−0.0008, +0.0195] | 30 / 13 |
| Background-only AUROC | +0.0339 | [+0.0191, +0.0479] | 37 / 6 |
| Personalized − generic | −0.0428 | [−0.0590, −0.0269] | 6 / 37 |
| Personalized − background-only | **−0.0244** | **[−0.0350, −0.0144]** | **9 / 34** |

Across draws, gain vs generic ranged from +0.0662 to +0.0923 at n=10, +0.0494 to +0.0690 at n=25, and +0.0367 to +0.0568 at n=50, each higher than +0.0331 from the single n=100 run. Do **not** treat these draws as independent tests or regard n=100 as equivalently replicated.

**Influential-patient sensitivity:** The decrease in mean gain vs generic from n=10 to n=100 persisted after excluding sub-051 (−0.0413), excluding sub-022 (−0.0461), or excluding both (−0.0447). These are exploratory diagnostics, not a rationale for removing these patients from the primary paper.

## Interpretation and caveats

1. **Stronger evidence than the original aggregate comparison.** Holding patients and test windows fixed, performance rises far more for the generic than for the personalized model as more generic training patients are included. The incremental value over background-only retraining **also declines**. Therefore the narrowing measured gain is not solely an artifact of subtracting generic AUROC from a nearly constant personalized result. The patient-specific seizure contrast nevertheless remains positive on average (+0.0251) at n=100.
2. **Not a causal demonstration that baseline AUROC determines the gain.** Baseline strength co-varies with generic training sample size and composition, and w=1 was not tuned separately at each size. The same result may not hold for stronger model architectures, alternative sample weights, or deployed seizure-monitoring conditions.
3. **Avoid correlating generic AUROC and (personalized − generic) as decisive evidence.** These measures share the generic term; mechanical negative coupling and the AUROC ceiling can create associations. A descriptive patient-level scatterplot can be shown with this explicit caveat, but the paired cohort-size analysis is clearer.
4. **Scope:** LightGBM feature detector only. This does not explain the much smaller CBraMod adaptation effect nor establish event-level detection improvement.
5. **No confirmatory p-values:** The cohort-size experiment and all new bootstraps are exploratory. Correctly retain the original k=3 paired AUROC outcome, p=0.0704, as the preregistered confirmatory test.

## Suggested manuscript text (clearly label exploratory)

> In an exploratory cohort-size analysis, we evaluated the same 43 patients on identical subsequent EEG windows while varying the generic detector's training cohort from 10 to 100 patients. Mean generic AUROC increased from 0.764 to 0.817, whereas personalized AUROC increased only from 0.840 to 0.850. Accordingly, the mean personalization gain declined from +0.076 to +0.033 AUROC. A paired reanalysis of the patient-level results found a −0.0428 change in gain between the smallest and largest cohorts (95% exploratory patient-bootstrap CI, −0.0590 to −0.0269); 37 of 43 patients showed a decrease. The incremental contrast against background-only adaptation also declined, from +0.049 to +0.025 (paired change −0.0244, 95% CI −0.0350 to −0.0144). These patterns suggest diminishing incremental value from patient-specific seizure annotations as the generic training cohort becomes larger, but cannot disentangle generic baseline performance from cohort size and composition or the fixed adaptation-weight rule.

## Recommended next steps

- Include a revised cohort-size figure comparing **generic, personalized and background-only absolute AUROC**, together with their contrasts and patient-level paired uncertainty.
- Add the paired 10-to-100 changes and the own-seizure contrast to the Results and Discussion; preserve the exploratory label.
- Ask the team whether the existing pipeline can support a tightly specified sensitivity experiment on independently stronger generic models or tuning w within the training folds for each n. This **would require new model fits** and should not be claimed as done.
- Keep the sub-051 case study and LightGBM-vs-CBraMod model-dependence analysis in the broader archival roadmap; neither is resolved by cohort-size scaling alone.
- Do not rewrite the abstract as proving baseline-dependence causally. A defensible statement: "The observed advantage of personalization narrowed as the generic training cohort increased; this was also evident relative to background-only adaptation."

## Package files

- `cohort_audit.json` — machine-readable summary and checks.
- `cohort_per_patient_averaged.csv` — 43×4 matched patient-level means, averaged over five draws at n<100.
- `cohort_per_patient_all_draws.csv` — 688 patient×cohort×draw records with three contrasts.
- `patient_slopes.csv`, `draw_level_summary.csv` — descriptive sensitivity outputs.
- `cohort_model_performance.png`, `cohort_contrasts.png`, `matched_patient_changes.png`, `patient_gain_trajectories.png` — figures.
- `analyze_cohort_sizes.py` — reproducibility script (requires the original ZIP or its extracted directory).
