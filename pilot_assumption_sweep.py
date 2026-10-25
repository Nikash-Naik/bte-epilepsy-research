from pathlib import Path
import hashlib
import argparse
import json
import os
import subprocess
import sys
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get(
    "SEIZEIT2_DATA_ROOT", str(Path.home() / "PyCharmMiscProject")
)).expanduser().resolve()
OUT = DATA_ROOT / "pilot_assumption_sweep_gap_fixed"

# One assumption changes at a time.
JOBS = [
    ("baseline", 10, 60, 1),
    ("background_5", 5, 60, 1),
    ("background_20", 20, 60, 1),
    ("mask_30", 10, 30, 1),
    ("mask_120", 10, 120, 1),
    ("weight_5", 10, 60, 5),
    ("weight_10", 10, 60, 10),
    ("weight_20", 10, 60, 20),
]

RUN = """
import sys
from pathlib import Path
import task3_k1_personalization as t

folder, background, margin, weight, limit, primary_ids, run_starts = sys.argv[1:]

assert not (set(t.A) & set(t.B))

t.OUTPUT = Path(folder)
t.BACKGROUND_PER_SEIZURE = int(background)
t.MASK_MARGIN = int(margin)
t.PATIENT_WEIGHT = float(weight)

sys.argv = [t.__file__, "--limit", limit]
if primary_ids != "":
    sys.argv += ["--primary-ids", primary_ids]
if run_starts != "":
    sys.argv += ["--run-starts-csv", run_starts]
t.main()
"""

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=2)
parser.add_argument("--primary-ids", type=Path)
parser.add_argument("--run-starts-csv", type=Path)
args = parser.parse_args()

if args.limit not in (2, 29):
    parser.error("Choose --limit 2 or --limit 29")

area = OUT / f"n{args.limit:02d}"
area.mkdir(parents=True, exist_ok=True)

# Fingerprint the exact core script. Don't reuse results when its code changes.
source = SCRIPT_DIR / "task3_k1_personalization.py"
if not source.is_file():
    raise FileNotFoundError(f"Copy corrected core script to {source}")
source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
primary_path = args.primary_ids.expanduser().resolve() if args.primary_ids else None
run_starts_path = args.run_starts_csv.expanduser().resolve() if args.run_starts_csv else None
# Check before training any model, even when cached files exist.
if primary_path:
    import task3_k1_personalization as t
    t.read_primary_ids(primary_path)
if run_starts_path:
    import task3_k1_personalization as t
    t.load_run_start_manifest(run_starts_path)

results = []
patients_baseline = None

for i, (name, bg, margin, weight) in enumerate(JOBS, 1):
    folder = area / name
    csv = folder / "k1_patient_results.csv"
    config_file = folder / "sweep_config.json"

    config = {
        "background": bg,
        "mask_margin": margin,
        "patient_weight": weight,
        "limit": args.limit,
        "source_sha256": source_sha256,
        "test_rule": "whole_post_gap_runs_v1",
        "primary_ids_sha256": (
            hashlib.sha256(primary_path.read_bytes()).hexdigest()
            if primary_path else None
        ),
        "run_starts_sha256": (
            hashlib.sha256(run_starts_path.read_bytes()).hexdigest()
            if run_starts_path else None
        ),
    }

    print(f"[{i}/{len(JOBS)}] {name}", flush=True)

    if not csv.exists() or not config_file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "run.log"

        command = [
            sys.executable, "-c", RUN,
            str(folder), str(bg), str(margin),
            str(weight), str(args.limit),
            str(primary_path) if primary_path else "",
            str(run_starts_path) if run_starts_path else "",
        ]

        with log.open("w") as f:
            completed = subprocess.run(
                command,
                cwd=SCRIPT_DIR,
                stdout=f,
                stderr=subprocess.STDOUT,
            )

        if completed.returncode != 0:
            raise RuntimeError(
                f"{name} failed. See {log}"
            )

        config_file.write_text(
            json.dumps(config, indent=2)
        )
    elif json.loads(config_file.read_text()) != config:
        raise RuntimeError(
            f"Cached results for {name} were generated using different "
            f"settings or code. Move/remove {folder} before rerunning."
        )

    df = pd.read_csv(csv)

    if not (1 <= len(df) <= args.limit):
        raise RuntimeError(
            f"{name}: expected 1 to {args.limit} evaluated patients, "
            f"found {len(df)}"
        )
    patients = set(df["patient"])
    if len(patients) != len(df):
        raise RuntimeError(f"{name}: duplicate patient results")
    if patients_baseline is None:
        patients_baseline = patients
    elif patients != patients_baseline:
        raise RuntimeError(
            f"{name}: evaluated patient IDs differ from baseline; "
            "comparison is not matched"
        )

    results.append({
        "variant": name,
        "background": bg,
        "mask_margin": margin,
        "patient_weight": weight,
        "patients": len(df),
        "mean_gain": df["gain_auc"].mean(),
        "median_gain": df["gain_auc"].median(),
        "sd_gain": df["gain_auc"].std(ddof=1),
    })

    print(
        f"Mean gain: {results[-1]['mean_gain']:+.5f}",
        flush=True
    )

comparison = pd.DataFrame(results)
output = area / "assumption_sweep_comparison.csv"
comparison.to_csv(output, index=False)

print("\nPILOT ASSUMPTION COMPARISON")
print(comparison.to_string(index=False))
print("\nSaved:", output)
