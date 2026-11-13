"""Reproducibility check: compare two complete result folders (official run vs rerun from a code tag).

Compares, for all 8 configurations: per-window scores (same windows, labels, every score column),
per-patient result tables, summary statistics, leak checks; plus the sealed rehearsal table hash and
w selection. Reads no rehearsal gains. Writes a plain-text report.

Usage: python code/compare_runs.py --a <official> --b <rerun> --out validation/reproducibility_<date>.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CONFIGS = ["primary_k3_g6", "k1_g6", "k5_g6", "same_k1", "same_k3", "same_k5", "k3_g12", "k3_g24"]
KEY = ["patient_id", "run", "start_s"]


def res_name(c: str) -> str:
    return "primary" if c == "primary_k3_g6" else f"estimates_{c}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    x = ap.parse_args()
    lines, ok_all = [], True

    def rep(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        lines.append(f"{'MATCH' if ok else 'DIFF '}  {name}: {detail}")

    h = [hashlib.sha256((r / "w_rehearsal.csv").read_bytes()).hexdigest() for r in (x.a, x.b)]
    rep("sealed rehearsal table (hash only)", h[0] == h[1], h[0][:16])
    w = [json.loads((r / "w_selection.json").read_text())["w_by_fold"] for r in (x.a, x.b)]
    rep("w selection", w[0] == w[1], str(w[0]))
    for c in CONFIGS:
        s = [pd.read_csv(r / f"scores_{c}.csv.gz") for r in (x.a, x.b)]
        same = s[0][KEY + ["label"]].equals(s[1][KEY + ["label"]])
        cols = [k for k in s[0].columns if k not in KEY + ["label"]]
        diff = max(float(np.abs(s[0][k].to_numpy() - s[1][k].to_numpy()).max()) for k in cols) if same else float("nan")
        rep(f"per-window scores [{c}]", same and diff == 0.0, f"{len(s[0]):,} windows; columns {cols}; max |diff| {diff:.1e}")
        pp = [pd.read_csv(r / f"{res_name(c)}_per_patient.csv") for r in (x.a, x.b)]
        num = pp[0].select_dtypes("number").columns
        dpp = float((pp[0][num] - pp[1][num]).abs().max().max()) if pp[0].patient_id.equals(pp[1].patient_id) else float("nan")
        rep(f"per-patient results [{c}]", dpp == 0.0, f"max |diff| {dpp:.1e}")
        js = [json.loads((r / f"{res_name(c)}.json").read_text()) for r in (x.a, x.b)]
        drop = {"date", "code_commit", "scores_file", "scores_sha256", "label"}
        a_, b_ = ({k: v for k, v in j.items() if k not in drop} for j in js)
        a_["test_window_check"], b_["test_window_check"] = (j["test_window_check"]["status"] for j in js)
        rep(f"summary statistics [{c}]", a_ == b_, "all statistics identical (date/commit/paths excluded)")
        lk = [json.loads((r / f"leak_{c}.json").read_text()) for r in (x.a, x.b)]
        rep(f"leak check [{c}]", lk[0]["overall"] == lk[1]["overall"] == "PASS" and lk[0]["n_windows"] == lk[1]["n_windows"],
            f"both PASS, {lk[0]['n_windows']:,} generic training windows")
    text = "\n".join([f"Reproducibility check, {datetime.now():%Y-%m-%d %H:%M}",
                      f"A (official): {x.a}", f"B (rerun from tag results-v1.1, fresh environment): {x.b}", "",
                      *lines, "", f"OVERALL: {'REPRODUCED EXACTLY' if ok_all else 'DIFFERENCES FOUND'}"]) + "\n"
    x.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
