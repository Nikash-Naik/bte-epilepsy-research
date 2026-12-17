# SeizeIT2 BP1 follow-up — smooth event-rate threshold calibration

Prefer the companion Colab notebook. It embeds this package, including previous held-out result rows and the input manifest. Use exactly the same shared Drive data and `bte-epilepsy-research-main (8).zip` used in the previous experiment. The repository is unchanged. New results go to a separate folder. No full patient-level run was possible in the preparation environment: 43 full feature parquet files and 125 generic background subsamples are not mounted there. Synthetic checks passed. This is an exploratory proposed protocol requiring team review before new outcome evaluation.

Local CLI (optional): install `requirements.txt` in an isolated environment, set REPO and DATA as in the previous experiment, then:

```bash
python test_engineering.py "$REPO"
python test_smooth.py "$REPO"
python run_smooth.py --repo "$REPO" --data "$DATA" --out preflight --mode check
# after team approves PROTOCOL.md:
python -u run_smooth.py --repo "$REPO" --data "$DATA" --out smoke --mode run --smoke --approve-posthoc
# after smoke passes:
python -u run_smooth.py --repo "$REPO" --data "$DATA" --out full --mode run --approve-posthoc
```

The smoke run is an engineering check, not scientific reporting. Previous full and reduced model event outcomes and original full-model test scores must reproduce. Never bypass a mismatch. Fit failures are legitimate and explicitly retained. Review per-patient results, coverage, diagnostics, tail knots, paired contrasts and the manifest; interpret sensitivity and false alarms jointly. The code refits the original classifiers to recover unsaved pre-test calibration predictions; it does not tune models. No CBraMod or raw EEG files required. The long-background arm is in-sample for the original personalized classifier, unseen by generic; it is not a 24-hour independent gap experiment.

Send back the complete result ZIP, including `COMPLETE.txt`. Runs do not automatically resume. Keep the shared data unchanged.
