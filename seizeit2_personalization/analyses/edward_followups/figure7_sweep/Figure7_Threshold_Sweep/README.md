# Figure 7 — retrospective full-range threshold grid

Prepared for Kiran's revision. **Status: code and reference audit complete; actual test-score replay, sweep, and figures not run.** The exact official 8,754,514-row `scores_primary_k3_g6.csv.gz` is not in the archived repo or supplied files. Obtain it from Sindhya/the original v1.1 run. No EEG features, refitting, or new model training are needed if these saved scores are available.

## Inputs and approval

- `frozen/` contains the unchanged A7 runner, scorer, postprocessing, split, recording and seizure metadata and official events.csv copied from `bte-epilepsy-research-main (7).zip` (archive dated Nov 18). Hash manifest checks all bundled files. `reference_audit/original_operating_points.csv` is read-only reproduction of the three existing operating points; **not a new curve**.
- Original score SHA-256: `d78ddda1b3e93a163659744459ebcb9c47b604464dc7664a6457c2fd50375641`. Required column order: `run,start_s,label,patient_id,generic,personalized,background_only,other_patient_s0,other_patient_s1`. If you have an equivalent recompressed file, do not bypass hash guard; team must verify provenance and amend pins explicitly.
- Kiran requests the sweep; get Sindhya's sign-off on the actual grid, comparator policies, matching tolerance, and protected retrospective scoring. After explicit approval, copy `approval.example.json` to `approval.json`, record the actual approver and protocol reference, and set the authorization field to true. The approval record is a local guard, not an authentication mechanism. Do not change the frozen original results.

## Run

Unzip in a new folder outside the frozen repository. In your existing Python environment:

```bash
cd Figure7_Threshold_Sweep
python -m pip install numpy pandas matplotlib
python -m unittest -v test_sweep
python sweep.py --preflight-only --out my_reference_audit
# After approval and obtaining the original file:
python -u sweep.py --scores "$HOME/Downloads/scores_primary_k3_g6.csv.gz" \
  --approval approval.json --out figure7_results 2>&1 | tee figure7_run.log
```

Use a fresh output path; script refuses overwrites. Entire score file is loaded into RAM, several GB of available memory recommended; sweep may be computationally expensive (thousands of thresholds across the five score streams). It prints progress per patient. Before any new thresholds are evaluated, all 774 original patient/variant/target results must replay, including integer alarm counts and recorded/usable hours. If any replay fails, stop and reconcile scorer version, file hash, and numerical precision with the team. Do not reinterpret an incomplete run as a completed sweep.

## Methods

- Original 43 patients, k=3, g=6h, same frozen test windows and chronological boundary. Original reference has 451 seizures, 2446.046 recorded hours, 2432.415 usable hours. The primary **test** false-alarm denominator is recorded test time, as in frozen A7 event results (not the calibration-background exposure denominator). Secondary usable-hours rate is retained. No changes to A7 alarm handling: causal 30-window smoothing, resets, 300s refractory, merge gaps <90s, split >300s, original seizure matching and straddling policy.
- Common-threshold grid: 0–1 in .0025 steps plus tail points and an explicit no-alarm threshold. All variants use the same threshold grid; threshold-only shares generic scores, so no separate curve in this panel. Finite dense grid, not an exhaustive enumeration of every distinct smoothed score.
- Calibrated-policy grid: shift the logit of each existing target-2 calibration threshold by a common offset -12 to 12 (step .1) across patients, plus all-score/no-alarm endpoints. The zero shift preserves the original target-2 thresholds. This includes a separate threshold-only policy and a personalized policy using original calibration anchors. These are *retrospective policy families*, not newly independently calibrated deployment thresholds.
- Report patient-macro sensitivity and FAR, as in original Figure 7. Other-patient curves average both seeds at each shared grid point. No monotonic assumption about alarms. For each FAR cap (.25,.5,1,2,5,10), select best sensitivity under that cap separately per model, and report both achieved rates. A shared cap does not ensure equal achieved rates: the provisional matched flag requires absolute difference <= min(.25, .1*cap), to be approved in advance. No interpolation; if mismatch, label comparison shared-cap only. Bootstrap patients in pairs (10,000, seed 0), reselect within each resample, report exploratory percentile CIs. CIs are for shared-cap differences, not conditional on matched flag. No multiplicity-adjusted or confirmatory claims.
- Plots show actual grid points and attainable sensitivity frontier (step function), open circles at achieved cap-selected points, crosses at existing calibrated points in policy panel. X axis focuses on 0–10 FAR/day; full-range points remain in CSV. No connecting three historical points to pretend they are a curve. If grid resolution is insufficient for matched rates, propose a finer grid and document it as a subsequent exploratory amendment, not silently tune.

## Outputs after full successful run

`replay_pass.json`, `patient_sweep.csv.gz`, `curve_points.csv`, `shared_budget_comparisons.csv`, `figure7_common_threshold.png/.svg`, `figure7_calibrated_shift.png/.svg`, `manifest.json`. Send the entire output folder for review, including run log. Primary manuscript comparison of personalized vs threshold-only is in calibrated_shift rows of shared_budget_comparisons.csv. All estimates are descriptive test-selected trade-offs; no prospective sensitivity or clinical deployment claims.
