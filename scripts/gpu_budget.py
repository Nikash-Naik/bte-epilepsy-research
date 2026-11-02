"""Sum GPU time from the per-patient logs and compare with the proposal's budget.

Usage: python scripts/gpu_budget.py LOG.csv [LOG.csv ...]
Budget: < 25 GPU-hours for the generic strongest model, < 60 GPU-hours including personalization.
"""
import sys

import pandas as pd

GENERIC_H, TOTAL_H = 25, 60


def main() -> None:
    log = pd.concat([pd.read_csv(p) for p in sys.argv[1:]], ignore_index=True)
    gpu = log[log["device"] != "cpu"]
    hours = gpu["seconds"].sum() / 3600
    print(f"{len(log)} patient-steps, {gpu['n_windows'].sum():,} windows on GPU, {hours:.2f} GPU-hours")
    print(f"generic budget {GENERIC_H} h: {'OK' if hours < GENERIC_H else 'OVER'}; total budget {TOTAL_H} h: {'OK' if hours < TOTAL_H else 'OVER'}")
    if len(gpu):
        print(f"throughput {gpu['n_windows'].sum() / gpu['seconds'].sum():,.0f} windows/s")


if __name__ == "__main__":
    main()
