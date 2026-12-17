# Experiment 3 — PyCharm / macOS

This package adds an exploratory experiment without changing your shared Git repository. Review `PROTOCOL.md` with the team. `heldout_calibration.py` was written against the supplied repository archive (commit 3872170ff700bd6dc58ceabafa527657f3efc827). The full data were not available in this environment. Engineering tests passed, including the real sub-051 feature CSV's split and test duration. No actual new performance results have been calculated.

## Inputs

Create `~/Downloads/seizeit2_calibration_data/` with:

```
seizeit2_calibration_data/
  features/sub-001.parquet ... (43 primary patients; downloading all 125 is OK)
  background_subsample/sub-001.parquet ... sub-125.parquet
  scores_primary_k3_g6.csv.gz
```

Download from the team's Drive:
* https://drive.google.com/drive/folders/1XS3nL1Qtn0hWGu0Y_40L7gYG-BIU6AJD
* https://drive.google.com/drive/folders/1_o5wAD4jcVMaUWklxHjpnCH6JojCs0ef
* https://drive.google.com/file/d/1Uw__WDuWS6I4wTWmyS_m5DoYgH5wXQxG/view?usp=drivesdk

Do not unzip the .csv.gz. Unzip any Drive-generated folder ZIPs; avoid nested features/features or background_subsample/background_subsample directories. If Drive creates multiple ZIPs, merge their contents. The archive's `seizeit2_personalization/data_summary`, `splits_exact`, `results_v1.1`, `results_a7_v1.1` and `validation` directories provide the remaining input metadata. Use the exact supplied archive instead of pulling an unreviewed later branch. Keep all outputs local to your machine.

## Commands in the PyCharm terminal

Unzip the package in Downloads (folder name `Heldout_Calibration`), and point REPO to the extracted repository (or your existing checkout IF it is the same reviewed version). Install into a separate Python 3.12 virtual environment to avoid changing tf312. If `lightgbm` reports `libomp.dylib` missing, install `libomp` via `brew install libomp` if Homebrew is available.

```bash
cd "$HOME/Downloads/Heldout_Calibration"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export REPO="$HOME/PyCharmMiscProject/bte-epilepsy-research"
export DATA="$HOME/Downloads/seizeit2_calibration_data"
python test_engineering.py "$REPO"
python heldout_calibration.py --repo "$REPO" --data "$DATA" --out "$HOME/Downloads/calibration_preflight" --mode check
```

If `python3.12` is unavailable, use `python` from your known Python 3.12 interpreter to create the environment. Check `python --version` first. The preflight hashes inputs and produces `eligibility.csv` and `manifest.json`, without training models or opening test prediction values. Review that eligibility and freeze the protocol before any new scoring. After team approval:

```bash
python -u heldout_calibration.py --repo "$REPO" --data "$DATA" --out "$HOME/Downloads/calibration_smoke" --mode run --smoke --approve-posthoc
```

This runs one deterministically selected eligible patient for engineering validation, not inferential reporting. If it passes, run the full study into a fresh directory:

```bash
python -u heldout_calibration.py --repo "$REPO" --data "$DATA" --out "$HOME/Downloads/calibration_full" --mode run --approve-posthoc
```

Do not bypass a reproduction mismatch. Dependencies here use the repository's documented LightGBM, numpy, pandas, scikit-learn and pyarrow versions where possible; the original Windows training environment may differ. A cross-platform mismatch requires investigation and may require the original environment. All patient rows are checkpointed after each completed patient, but this version does not automatically resume interrupted runs; start a fresh output directory to rerun. The exact nonzero-cap search may be computationally expensive. The reference predictions are partitioned locally; no need to upload them. The script doesn't access the network.

## Send back (not raw EEG or test predictions)

* preflight: `eligibility.csv`, `manifest.json`
* smoke/full: `reproduction_audit.csv`, `per_patient.csv`, `summary.csv`, `paired_contrasts.csv`, `COMPLETE.txt`, and terminal error if any. If an error occurs send the audit and full traceback. `COMPLETE.txt` is written only after successful summary.

All new analyses are exploratory. Do not use the smoke patient to adjust the protocol or draw a conclusion. The script verifies test score reproduction and original A7 event counts before scoring new conditions for each patient. A full run has not been validated in this environment; the provided checks and baseline reproduction gates are intended to catch differences before results are used.
