"""Final leak check across all outputs (Week 4). Writes a plain-text report; reads no outcome values.

Collects or re-runs, in one place:
  L1 frozen inputs      split files match prereg §14 hashes; data_summary inputs match access log row 42
  L2 split/annotation   validate_exact_leakage.py (periods, gap rule, donors, eligibility)
  L3 cohorts            audit_ready.py (counts; pilot Group B vs primary 43 disjoint)
  L4 windows            feature-window audit (labels, run bounds, duplicates) has 0 violations
  L5 generic models     every configuration's generic consumed-window check (G1-G4) is PASS
  L6 test windows       every result's test-window check against periods_k.csv is PASS
  L7 protocol tag       every result and score file was produced under prereg-v1.1
  L8 sealed rehearsal   select_w.py re-validates the sealed table; hash matches access log row 37
  L9 personalization    P_k (training) ends before T_k (test) for every eligible configuration used

Usage (from seizeit2_personalization/):
    python code/final_leak_check.py --results <seizeit2_runs/v1.1> --out validation/leak_check.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {"splits_exact/folds.csv": "926aed048cce1504bf5292a62a65f763b496393aa22a8a02cbc1e327552f0050",
          "splits_exact/periods_k.csv": "e19ab571aea93afef7d8067441ed67588c0a8eb0978a7809527854af97e1319c",
          "splits_exact/donors.csv": "577dbe664179e0ab8db098173bc41cf66e1a05cc5290273b00af4733c15bb2f9",
          "data_summary/recordings_exact.csv": "c9cba096b4134ca4147026f0f5ad01074331b288278d799911277c7e1cb6b719",
          "data_summary/seizures.csv": "baa3949470f9039aaa4bc6cd2154cd32722c406d776d0e523e1d313423c822c4"}
REHEARSAL_SHA = "a395bdf955bbf3f6b879a2cd2216d7308c884192b1fd50afbbaa8db6a1598f91"
CONFIGS = {"primary_k3_g6": (3, 6, 3), "k1_g6": (1, 6, 1), "k5_g6": (5, 6, 5), "same_k1": (1, 6, 5),
           "same_k3": (3, 6, 5), "same_k5": (5, 6, 5), "k3_g12": (3, 12, 3), "k3_g24": (3, 24, 3)}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd: list[str]) -> tuple[bool, str]:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = a.results
    lines, ok_all = [], True

    def report(name: str, ok: bool, detail: str) -> None:
        nonlocal ok_all
        ok_all &= ok
        lines.append(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    bad = [f for f, h in FROZEN.items() if sha(ROOT / f) != h]
    report("L1 frozen inputs", not bad, "5 files match recorded SHA-256" if not bad else f"mismatch: {bad}")

    ok, last = run([sys.executable, "code/validate_exact_leakage.py"])
    report("L2 split/annotation audit (18 checks)", ok and last.startswith("PASS"), last)
    ok, last = run([sys.executable, "code/audit_ready.py"])
    report("L3 cohorts and pilot/primary separation", ok, last)

    fw = pd.read_csv(ROOT / "validation/feature_window_audit_2026-11-04.csv")
    v = int(fw[[c for c in fw.columns if c.startswith("W")]].sum().sum())
    report("L4 feature windows (41.5 M; labels, bounds, duplicates)", v == 0, f"{v} violations")

    for name in CONFIGS:
        lk = json.loads((R / f"leak_{name}.json").read_text())
        g = lk["checks"]
        report(f"L5 generic consumed windows [{name}]", lk["overall"] == "PASS" and lk["mode"] == "per-patient",
               f"{lk['n_windows']:,} windows; G1 {g['G1 fold isolation']['status']}, G2 {g['G2 coverage']['status']}, "
               f"G3 {g['G3 run bounds']['status']}, G4 {g['G4 test-period rule']['status'].split(' ')[0]} (per-patient rule)")

    for name, (k, gap, tk) in CONFIGS.items():
        res = json.loads((R / ("primary.json" if name == "primary_k3_g6" else f"estimates_{name}.json")).read_text())
        meta = json.loads((R / f"scores_{name}_meta.json").read_text())
        consistent = (res["personalization_k"], res["gap_h"], res["k"]) == (k, gap, tk) == (meta["k"], meta["gap_h"], meta["test_k"])
        report(f"L6 test windows vs frozen periods [{name}]", res["test_window_check"]["status"] == "PASS" and consistent,
               f"n={res['n_patients']}, {res['n_windows']:,} windows, k={k}, gap={gap} h, test windows from k={tk}")
        report(f"L7 protocol tag [{name}]", res["prereg_tag"] == meta["prereg_tag"] == "prereg-v1.1",
               f"result tag {res['prereg_tag']} @ {str(res['prereg_tag_commit'])[:8]}; score tag {meta['prereg_tag']}; "
               f"strict={meta['strict']}, montage={meta['montage']}, overlap={meta['overlap_rule']}, w={sorted(set(meta['w_by_fold'].values()))}")

    reh = R / "w_rehearsal.csv"
    sel = json.loads((R / "w_selection.json").read_text())
    tmp = R / "_recheck_w_selection.json"
    ok, _ = run([sys.executable, "code/select_w.py", "--rehearsal", str(reh), "--splits", "splits_exact", "--out", str(tmp)])
    re = json.loads(tmp.read_text()) if ok else {}
    tmp.unlink(missing_ok=True)
    report("L8 sealed rehearsal", ok and sha(reh) == REHEARSAL_SHA and sel["sealed"] and re.get("w_by_fold") == sel["w_by_fold"],
           f"table hash matches row 37; select_w validation re-run passes; w_by_fold {sel['w_by_fold']}; gains not read")

    p = pd.read_csv(ROOT / "splits_exact/periods_k.csv")
    p = p[p.eligible.astype(str).str.lower() == "true"]
    used = pd.concat([p[(p.k == k) & (p.gap_h == g)] for k, g, _ in CONFIGS.values()]).drop_duplicates(["patient_id", "k", "gap_h"])
    bad = used[(used.pers_last_run >= used.test_first_run) | (used.test_start_h < used.pers_end_h - 1e-9)]
    report("L9 personalization period before test period", bad.empty,
           f"{len(used)} eligible (patient, k, gap) rows: last P_k run < first T_k run and T_k start >= P_k end")

    pending = ["CBraMod (secondary model): consumed-window leak check pending Nikash's run (prereg.md §13 2026-11-09 scope)",
               "Event metrics / threshold-only: not computed yet (scorer pending); no event outputs to check",
               "Tanishq's test_windows/ rebuild (1e-6 s tolerance): cross-check re-run pending; not an input to the results"]
    text = "\n".join([
        f"Final leak check, {datetime.now():%Y-%m-%d %H:%M}",
        f"Results folder: {R}",
        f"Code: {subprocess.run(['git', 'describe', '--tags', '--always'], cwd=ROOT, capture_output=True, text=True).stdout.strip()}",
        "", *lines, "",
        "NOT COVERED (no outputs yet):", *[f"  - {x}" for x in pending], "",
        f"OVERALL: {'PASS' if ok_all else 'FAIL'} for all LightGBM window-level outputs (primary, controls, k-curves, gaps)",
    ]) + "\n"
    a.out.write_text(text, encoding="utf-8")
    print(text)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
