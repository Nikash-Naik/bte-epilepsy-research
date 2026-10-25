#!/usr/bin/env python3
"""Summarize exact saved k=1 patient results without rerunning the models."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_ROOT = Path(os.environ.get(
    "SEIZEIT2_DATA_ROOT", str(Path.home() / "PyCharmMiscProject")
)).expanduser().resolve()
DEFAULT_FILE = DEFAULT_DATA_ROOT / "task3_k1_pilot_gap_fixed" / "k1_patient_results.csv"


def summarize(path):
    df = pd.read_csv(path)
    required = {"patient", "generic_auc", "personal_auc", "gain_auc"}
    if not required.issubset(df.columns):
        raise ValueError("Missing required columns: " + ", ".join(sorted(required - set(df.columns))))
    if len(df) != 25 or df["patient"].nunique() != 25:
        raise ValueError("Expected exactly 25 unique evaluable patients")
    if not np.allclose(
        df["personal_auc"] - df["generic_auc"], df["gain_auc"],
        rtol=0, atol=1e-7,
    ):
        raise ValueError("Inconsistent generic/personalized gain columns")
    return {
        "patients": len(df),
        "generic_median": float(df["generic_auc"].median()),
        "generic_min": float(df["generic_auc"].min()),
        "generic_max": float(df["generic_auc"].max()),
        "mean_gain": float(df["gain_auc"].mean()),
        "median_gain": float(df["gain_auc"].median()),
        "sd_gain": float(df["gain_auc"].std(ddof=1)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()
    results = args.results.expanduser().resolve()
    metrics = summarize(results)
    print("Source:", results)
    for key, value in metrics.items():
        print(f"{key}: {value:.8f}" if key != "patients" else f"{key}: {value}")
    print("Patient-level values remain in the source CSV. No files were copied.")


if __name__ == "__main__":
    main()
