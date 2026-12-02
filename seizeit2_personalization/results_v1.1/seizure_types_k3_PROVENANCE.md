# Seizure-type breakdown, k = 3: how to reproduce

Applies to `results_v1.1/seizure_types_k3.json` / `_per_patient.csv` (feature model, LightGBM) and
`results_cbramod_v1.1/seizure_types_k3.json` / `_per_patient.csv` (CBraMod, PR #19).

## What the numbers are

Window-level estimates of a seizure type against background, prereg §8, descriptive only. For each
patient and seizure type: AUROC (and AUPRC) of that type's test seizure windows against **all** of the
patient's test background windows, for generic and each variant; gain = variant minus generic. Per
type: mean of per-patient gains over the patients who have that type in their test period, with a
patient bootstrap (10,000 resamples, seed 0, percentile, `score_primary.summarize`).

- These are not event-level results, and not subtype-versus-subtype contrasts.
- **A patient appears in every type group they have** (43 patients, 58 patient x type rows), so the
  groups overlap and are not independent. No test compares types.
- Types with fewer than 5 patients are listed with their count only (unknown onset: 1 patient).

## Code

`seizeit2_personalization/code/seizure_types.py` at commit **a40d396544a9667ee754731a9394c62ca2f3b748**,
branch `nikash/seizure-types`, **PR #23**. It must be merged before this PR, so that main holds the code.
Until then: `git show a40d396:seizeit2_personalization/code/seizure_types.py`.

The annotation-to-window join is `assign_types()` in that file. Each test seizure window takes the type
of the seizure it lies in, and a window inside two overlapping annotations goes to the earlier-onset
seizure (amendment A3c, the same rule as the labels). Test windows are first checked against the frozen
test periods with `score_primary.check_windows` (status PASS in both JSON files).

## Inputs

| Input | Location | SHA-256 |
|---|---|---|
| Seizure annotations | `seizeit2_personalization/data_summary/seizures.csv` (in the repo; identical on main and at a40d396) | `baa3949470f9039aaa4bc6cd2154cd32722c406d776d0e523e1d313423c822c4` |
| Recording table | `seizeit2_personalization/data_summary/recordings_exact.csv` (in the repo) | `c9cba096b4134ca4147026f0f5ad01074331b288278d799911277c7e1cb6b719` |
| Folds | `seizeit2_personalization/splits_exact/folds.csv` (in the repo) | `926aed048cce1504bf5292a62a65f763b496393aa22a8a02cbc1e327552f0050` |
| Test periods | `seizeit2_personalization/splits_exact/periods_k.csv` (in the repo) | `e19ab571aea93afef7d8067441ed67588c0a8eb0978a7809527854af97e1319c` |
| Feature-model test scores | `scores_primary_k3_g6.csv.gz`, **not in the repo** (protected test-period scores). The original is the output of Sindhya's v1.1 primary run (`seizeit2_runs/v1.1/`, see `primary.json`). | `d78ddda1b3e93a163659744459ebcb9c47b604464dc7664a6457c2fd50375641` |
| CBraMod test scores | `scores_k3_g6_t3.parquet`, **not in the repo**; team Google Drive `algoverse/cbramod_v1.1/` | `f59bfb798211e0c835109c1d12f3302149c6e33e67cec357d2f91bccc2cc693f` |

The score paths recorded in the JSON files are machine-specific. Identify the files by SHA-256, which
`seizure_types.py` records as `scores_sha256` and `seizures_sha256`.

## Command (from `seizeit2_personalization/`, at a40d396)

```
python code/seizure_types.py --scores <path to scores_primary_k3_g6.csv.gz> --reference generic \
    --variants personalized background_only --average other_patient=other_patient_s0,other_patient_s1 \
    --k 3 --gap 6 --seizures data_summary/seizures.csv --recordings data_summary/recordings_exact.csv \
    --splits splits_exact --allow-primary --prereg-tag prereg-v1.1 \
    --label "seizure types: feature model (LightGBM) k=3" --out results_v1.1/seizure_types_k3.json
```

For CBraMod, pass `--scores <path to scores_k3_g6_t3.parquet>` with label "seizure types: CBraMod k=3".
Both runs give 21,706 seizure windows in total.
