"""New convenience wrapper: regenerate the curve and CI CSVs from saved patient-level sweep rows, without running the raw-score sweep."""
import argparse
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Figure7_Threshold_Sweep'))
from sweep import summarize

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'patient_sweep.csv.gz')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    curves, budgets = summarize(pd.read_csv(a.input, float_precision='round_trip'), nboot=10000, seed=0)
    curves.to_csv(a.out / 'curve_points.csv', index=False)
    budgets.to_csv(a.out / 'shared_budget_comparisons.csv', index=False)
    matched = budgets[(budgets['mode'] == 'calibrated_shift') & (budgets.variant == 'personalized') & budgets.matched_within_tolerance]
    matched.to_csv(a.out / 'matched_pairs.csv', index=False)

if __name__ == '__main__':
    main()
