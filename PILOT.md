# SeizeIT2 exploratory pilot

Code and aggregate results for the time-ordered, k=1 behind-the-ear EEG personalization pilot.

## Cohorts and eligibility

- **Generic training:** 46 patients in `A_never_eligible`.
- **Personalization candidates:** 29 patients in `B_k1_not_k3` (see `pilot_29_ids.txt`). These groups were selected from the existing pilot cohort table; they were not sampled randomly.
- **Evaluated:** 25 of the 29 candidates. `sub-005`, `sub-025`, `sub-043` and `sub-064` had no eligible post-gap test seizure under the whole-recording rule.
- **Primary holdout:** the current team count is 43. The cohort cross-check was reported as completed, but the primary ID list and verification record are not part of this repository update. The optional `--primary-ids` argument independently checks a supplied 43-ID list against all 75 exploratory IDs without reading primary seizure annotations or scores.

## Pilot methods

The generic LightGBM is trained on Group A features. Each Group B patient's personalized model uses the generic training set plus the patient's personalization-period features: background EEG through the end of the recording containing the first seizure, and labeled seizure windows from that first seizure. Any other seizures in that recording are masked with the selected margin. This follows the written pilot protocol; the personalized model does not train on evaluation recordings.

The gap begins at the **end of the first seizure** and covers six cumulative hours of recorded EEG. Test recordings must begin at or after that cutoff. Recordings that span the cutoff are excluded rather than scored partially. Both models are evaluated on the same later recordings for each patient. The current period builder assumes numeric run order is chronological; provide an independently sourced timestamp manifest to audit this assumption (`--run-starts-csv`).

The sensitivity analysis changes one assumption at a time:

| Parameter | Default | Alternatives |
| --- | --- | --- |
| Generic background windows per seizure window | 10:1 | 5:1, 20:1 |
| Additional-seizure exclusion margin | 60 s | 30 s, 120 s |
| Total patient training weight | 1 | 5, 10, 20 |

## Results from the completed October 25 pilot

The included `assumption_sweep_comparison.csv` records eight completed configurations, with 25 patients evaluated in each. For the default configuration:

- Median generic patient AUROC: **0.9167**, range **0.4431–0.9918** (rounded from the saved terminal log).
- Mean personalized-minus-generic AUROC: **−0.0020085**.
- Median AUROC gain: **+0.0082908**.
- Sample SD of gain: **0.0676524**.

Background subsampling and masking alternatives produced similar mean gains. Increasing patient weight to 5, 10 and 20 produced more negative mean gains. These figures describe the existing pilot implementation; they are not results of running the newly packaged portability and verification changes.

The exact patient-level CSV (`k1_patient_results.csv`) is **not included**. It can be copied from the existing local `task3_k1_pilot_gap_fixed/` directory or from the saved sweep's `baseline/` directory after confirming the team's data-sharing rules. Four ineligible candidates do not have gains and should not be assigned zeroes.

## Running the code

Python dependencies: `numpy`, `pandas`, `pyarrow`, `lightgbm`, and `scikit-learn`.

The two Python scripts must sit together in the checked-out repository. They default to the data directory `~/PyCharmMiscProject`. To use another directory, set `SEIZEIT2_DATA_ROOT`; that directory should contain `data/` and `features_full/`.

```bash
export SEIZEIT2_DATA_ROOT="$HOME/PyCharmMiscProject"
python task3_k1_personalization.py --limit 29 \
  --primary-ids /path/to/primary_43_ids.txt
```

If an independent timestamp manifest is available, add `--run-starts-csv /path/to/run_starts.csv`. Its required columns are `patient,run,start_time` (ISO 8601 timestamps). It must cover all recording runs for each evaluated candidate and have strictly increasing timestamps in numeric run order.

To launch the full sensitivity analysis, run `python pilot_assumption_sweep.py --limit 29` with the same optional verification flags. The sweep resolves `task3_k1_personalization.py` from its **own directory**, not from a separate local project copy. It refuses to reuse cached results if the source checksum, settings, or supplied verification-file checksums differ. Existing cached results from the prior script version should be preserved; do not remove or overwrite them merely to test the updated wrapper.

## Repository notes

- `pilot_cohorts.csv` and `pilot_29_ids.txt` identify the pilot cohorts.
- `task3_k1_personalization.py` implements generic and k=1 personalized training.
- `pilot_assumption_sweep.py` runs the eight configurations and checks the evaluated patient set is matched across them.
- `assumption_sweep_comparison.csv` contains the completed aggregate comparison.
- Keep raw recordings, feature Parquets, model outputs, and any sensitive primary-cohort lists outside Git unless the team explicitly approves their inclusion.

## Exact patient-level headroom and gains

Run `python summarize_pilot_results.py` on the Mac holding the saved CSV (or pass `--results /path/to/k1_patient_results.csv`). It reads the exact existing results and prints the median and range of generic AUROC, gain summary, and patient count **without retraining** or copying patient-level files to Git. Share the source CSV with collaborators only through an approved channel.

The unit tests can be run from the repository checkout with `python -m unittest discover -s tests -v`. They use synthetic records and do not validate the actual EDF/Parquet contents.
