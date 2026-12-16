# Protocol amendment v1.5: extending the rehearsal grids below their lower boundary (exploratory)

**Amends:** `prereg.md` v1.0 and amendments v1.1, v1.2-CS, v1.3, v1.4. None is edited.
**Frozen:** 2026-12-16, git tag `prereg-v1.5`, before any score from these analyses exists.
**Status:** EXPLORATORY, outcome-informed: proposed after seeing that nested rehearsal chose the smallest
candidate in every fold (w = 1 for LightGBM, A4b; lr = 1e-5 for CBraMod last-layer fine-tuning, v1.3 R2b),
and with sub-051's −0.493 loss in mind. Estimates only; no p-values. The confirmatory result is unchanged.

## L1. LightGBM personalization weight below 1 (owner: Sindhya, laptop)
- **Rehearsal:** add w ∈ {0.25, 0.5} to the v1.1 nested rehearsal, built exactly as `personalize.py rehearsal`
  (same nested 3-fold generic models, same 43 rehearsal patients per fold set, same windows). Check: every
  (outer fold, patient) generic AUROC must equal the v1.1 rehearsal table.
- **Selection:** per outer fold, w = argmax of mean rehearsal gain over {0.25, 0.5, 1, 5, 10, 20} (v1.1 rows for
  1-20, which were sealed until primary scoring finished, plus the new rows); ties to the smaller w, as v1.1.
- **Scoring:** the 43 primary patients at w = 0.25 and 0.5 (personalized and background-only; w = 1 is the v1.1
  primary). Main exploratory estimate: mean gain over generic at each fold's selected w, with patient
  bootstrap 95% CI (10,000, seed 0), and the own-seizure contrast vs background-only.
- **Descriptive only:** the fixed-w curve (0.25, 0.5, 1) for all 43 patients. sub-051 is shown as one patient on
  that curve and is **not** used to choose w; any change in its loss is reported as descriptive.
- Code: `code/w_extension_v15.py` (imports `personalize.py` unchanged).

## L2. CBraMod last-layer fine-tuning learning rate below 1e-5 (owner: Sindhya, Colab)
- **Rehearsal:** add lr = 1e-6 (epochs 1 and 5) to the v1.3 R2b sealed rehearsal table with the same code,
  nested probes and patients; select per fold over lr ∈ {1e-6, 1e-5, 1e-4, 1e-3} × epochs {1, 5}, ties to the
  smaller lr then fewer epochs.
- **Run:** the 43 patients with the re-selected settings into a separate scores folder (`k3_g6_t3_v15`); the
  v1.3 R2b results are kept unchanged. Same variants and outputs as R2b.
- Code: `scripts/finetune_r2b.py` (`--lrs 1e-6`, `--grid 1e-6 1e-5 1e-4 1e-3`, `--settings-name
  r2b_settings_v15.json`, `--tag _v15`), run with the same GPU type throughout.

## Interpretation (fixed now)
Smaller w or lr moves every personalized model toward the generic one, shrinking both gains and losses. A
smaller loss for sub-051 at small w is therefore expected and is not by itself evidence that small w is better;
the mean over all 43 patients and the own-seizure contrast decide. If the extended rehearsal again picks the
new lower boundary, that is reported as such.

## Deviations-log row (appended to `prereg.md` §13)
| 2026-12-16 | Extend rehearsal grids below their boundary: LightGBM w ∈ {0.25, 0.5} added to {1, 5, 10, 20}; CBraMod R2b lr 1e-6 added to {1e-5, 1e-4, 1e-3}; re-select per fold by nested rehearsal; score the 43 at the new settings; estimates only | Rehearsal chose the smallest candidate in every fold for both models | **Exploratory, outcome-informed**; amendment v1.5, tag `prereg-v1.5` |
