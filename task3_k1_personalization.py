
#!/usr/bin/env python3
"""EXPLORATORY SeizeIT2 pilot: k=1 personalization for Group B.

Inputs: existing feature Parquet files, events.tsv, eeg.json.
Generic training: 46 Group A patients.
Personalization candidates: 29 Group B patients.

Test windows come from whole recordings beginning at least six cumulative
recorded EEG hours after the end of the first personalization seizure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score


# Data may be stored outside the Git repository.
ROOT = Path(
    os.environ.get(
        "SEIZEIT2_DATA_ROOT",
        str(Path.home() / "PyCharmMiscProject"),
    )
).expanduser().resolve()
FEATURES = ROOT / "features_full"
DATA = ROOT / "data"
OUTPUT = ROOT / "task3_k1_pilot_gap_fixed"

SEED = 0
GAP_SECONDS = 6 * 3600
MASK_MARGIN = 60
BACKGROUND_PER_SEIZURE = 10
PATIENT_WEIGHT = 1.0
BATCH = 65536

COLS = [
    "ch1_delta",
    "ch1_theta",
    "ch1_alpha",
    "ch1_beta",
    "ch1_line_length",
    "ch1_variance",
    "ch1_spectral_entropy",
    "ch2_delta",
    "ch2_theta",
    "ch2_alpha",
    "ch2_beta",
    "ch2_line_length",
    "ch2_variance",
    "ch2_spectral_entropy",
    "cross_channel_correlation",
]

GROUP_A = """
003 004 006 007 009 010 013 017 018 019 020 023 027 031
032 033 036 037 038 041 046 048 049 050 054 057 058
061 063 067 069 070 078 082 083 088 093 095 096 098
105 106 108 110 111 124
"""

GROUP_B = """
005 008 012 014 021 024 025 028 029 040 043 044 045
062 064 065 068 075 076 085 094 100 104 107 114 118
122 123 125
"""

A = tuple("sub-" + s for s in GROUP_A.split())
B = tuple("sub-" + s for s in GROUP_B.split())

assert len(A) == 46
assert len(B) == 29
assert not (set(A) & set(B))


def read_primary_ids(path: Path):
    """Check the supplied 43-ID holdout list without using primary outcomes."""
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path, dtype=str)
        if "patient" not in table.columns:
            raise ValueError("Primary CSV must contain a 'patient' column")
        ids = table["patient"].dropna().str.strip().tolist()
    else:
        ids = [
            item.strip()
            for line in path.read_text().splitlines()
            if not line.lstrip().startswith("#")
            for item in re.split(r"[,\s]+", line.strip())
            if item.strip()
        ]
    if len(ids) != 43 or len(set(ids)) != 43:
        raise ValueError("Expected exactly 43 distinct primary patient IDs")
    if any(re.fullmatch(r"sub-\d{3}", item) is None for item in ids):
        raise ValueError("Primary IDs must use the form sub-001")
    overlap = (set(A) | set(B)) & set(ids)
    if overlap:
        raise ValueError(
            "Primary/pilot overlap: " + ", ".join(sorted(overlap))
        )
    return {
        "status": "verified_against_supplied_file",
        "primary_n": len(ids),
        "primary_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def load_run_start_manifest(path: Path):
    """Optional independent timestamp check for ascending numeric run order."""
    table = pd.read_csv(path, dtype={"patient": str, "run": str})
    expected = {"patient", "run", "start_time"}
    if not expected.issubset(table.columns):
        raise ValueError("Run manifest needs patient,run,start_time columns")
    table["run"] = pd.to_numeric(table["run"], errors="raise").astype(int)
    table["start_time"] = pd.to_datetime(
        table["start_time"], utc=True, errors="raise"
    )
    if table["start_time"].isna().any():
        raise ValueError("Run manifest contains missing start times")
    if table.duplicated(["patient", "run"]).any():
        raise ValueError("Duplicate patient/run in run manifest")
    return table


def check_patient_run_order(patient, event_files):
    if RUN_START_MANIFEST is None:
        return
    rows = RUN_START_MANIFEST.loc[
        RUN_START_MANIFEST["patient"] == patient
    ].sort_values("run")
    expected_runs = [run_num(p) for p in event_files]
    if rows["run"].tolist() != expected_runs:
        raise RuntimeError(
            f"Missing or extra timestamp entries for {patient}"
        )
    if not rows["start_time"].is_monotonic_increasing or (
        rows["start_time"].diff().dropna() <= pd.Timedelta(0)
    ).any():
        raise RuntimeError(f"Numeric run order is not chronological: {patient}")


RUN_START_MANIFEST = None


def run_num(path: Path) -> int:
    match = re.search(r"_run-(\d+)_", path.name)

    if not match:
        raise ValueError(f"Missing run number: {path}")

    return int(match.group(1))


def parquet_for_event(event_file: Path) -> Path:
    patient = event_file.parent.parent.parent.name

    name = event_file.name.replace(
        "_events.tsv",
        "_eeg_features.parquet",
    )

    return FEATURES / patient / name


def make_index():
    groups = defaultdict(list)

    for path in sorted(
        FEATURES.glob("sub-*/*_features.parquet")
    ):
        groups[path.parent.name].append(path)

    expected = set(A) | set(B)

    if set(groups) != expected:
        raise RuntimeError(
            "Feature patients differ from the agreed "
            "75-patient pilot. Stopping."
        )

    for patient in groups:
        marker = (
            FEATURES
            / patient
            / "pilot_extract_verified.json"
        )

        if not marker.is_file():
            raise RuntimeError(
                f"Missing verification marker: {patient}"
            )

    return groups


def batches(paths, columns):
    for file in paths:
        parquet = pq.ParquetFile(file)

        actual = set(parquet.schema_arrow.names)

        if not set(columns).issubset(actual):
            raise RuntimeError(
                f"Missing columns in {file}"
            )

        for batch in parquet.iter_batches(
            batch_size=BATCH,
            columns=columns,
        ):
            yield batch


def extract_xy(batch):
    ys = batch.column(len(COLS)).to_numpy(
        zero_copy_only=False
    )

    good = (ys == 0) | (ys == 1)

    xcols = []

    for i in range(len(COLS)):
        vec = np.asarray(
            batch.column(i).to_numpy(
                zero_copy_only=False
            ),
            dtype=np.float32,
        )

        vec[~np.isfinite(vec)] = np.nan
        xcols.append(vec)

    x = np.column_stack(xcols)

    return (
        x[good],
        ys[good].astype(np.uint8),
    )


def get_generic_training(index):
    xs = []
    ys = []

    for patient in A:
        npos = 0
        nneg = 0

        for batch in batches(
            index[patient],
            ["label"],
        ):
            y = batch.column(0).to_numpy(
                zero_copy_only=False
            )

            npos += int(
                np.count_nonzero(y == 1)
            )
            nneg += int(
                np.count_nonzero(y == 0)
            )

        if npos < 1:
            raise RuntimeError(
                f"{patient} has no seizure windows"
            )

        probability = min(
            1.0,
            BACKGROUND_PER_SEIZURE
            * npos
            / max(nneg, 1),
        )

        rng = np.random.default_rng(
            SEED + int(patient[-3:])
        )

        count_p = 0
        count_n = 0

        for batch in batches(
            index[patient],
            COLS + ["label"],
        ):
            x, y = extract_xy(batch)

            keep = (
                (y == 1)
                | (
                    (y == 0)
                    & (
                        rng.random(len(y))
                        < probability
                    )
                )
            )

            if np.any(keep):
                xs.append(x[keep])
                ys.append(y[keep])

                count_p += int(
                    np.count_nonzero(y[keep] == 1)
                )
                count_n += int(
                    np.count_nonzero(y[keep] == 0)
                )

        print(
            f"Generic {patient}: "
            f"{count_p:,} seizure windows, "
            f"{count_n:,} background windows",
            flush=True,
        )

    x = np.concatenate(xs)
    y = np.concatenate(ys)

    if not (
        np.any(y == 0)
        and np.any(y == 1)
    ):
        raise RuntimeError(
            "Generic training sample has only one class"
        )

    print(
        f"Generic training sample: "
        f"{len(y):,} windows",
        flush=True,
    )

    return x, y


def intervals_for_patient(patient):
    eegdir = (
        DATA
        / patient
        / "ses-01"
        / "eeg"
    )

    events = sorted(
        eegdir.glob("*_events.tsv"),
        key=run_num,
    )

    if not events:
        raise RuntimeError(
            f"No annotation files for {patient}"
        )

    check_patient_run_order(patient, events)

    runs = []
    seen = set()
    elapsed = 0.0
    seizures = []

    for evfile in events:
        n = run_num(evfile)

        if n in seen:
            raise RuntimeError(
                f"Repeated run number: {patient}, {n}"
            )

        seen.add(n)

        featfile = parquet_for_event(evfile)

        if not featfile.is_file():
            raise RuntimeError(
                f"Missing feature file: {featfile}"
            )

        metadata_path = Path(
            str(evfile).replace(
                "_events.tsv",
                "_eeg.json",
            )
        )

        if not metadata_path.is_file():
            raise RuntimeError(
                f"Missing metadata: {metadata_path}"
            )

        metadata = json.loads(
            metadata_path.read_text()
        )

        table = pd.read_csv(
            evfile,
            sep="\t",
        )

        required = {
            "eventType",
            "onset",
            "duration",
        }

        if not required.issubset(
            table.columns
        ):
            raise RuntimeError(
                f"Missing event columns: {evfile}"
            )

        dur = float(
            metadata.get(
                "RecordingDuration",
                np.nan,
            )
        )

        if (
            not np.isfinite(dur)
            or dur <= 0
        ):
            raise RuntimeError(
                f"Invalid duration: {evfile}"
            )

        side = str(
            metadata.get(
                "EEGMontage",
                "",
            )
        ).strip().lower()

        if side not in (
            "left",
            "right",
            "generalized",
        ):
            raise RuntimeError(
                f"Unexpected montage: {evfile}"
            )

        run = {
            "number": n,
            "event_file": evfile,
            "features": featfile,
            "start": elapsed,
            "end": elapsed + dur,
            "duration": dur,
            "side": side,
        }

        for row in table.itertuples(
            index=False
        ):
            typ = str(
                getattr(row, "eventType")
            ).lower().strip()

            if typ.startswith("sz"):
                onset = float(
                    getattr(row, "onset")
                )

                length = float(
                    getattr(row, "duration")
                )

                if not (
                    np.isfinite(onset)
                    and np.isfinite(length)
                    and length > 0
                ):
                    raise RuntimeError(
                        f"Bad seizure annotation: {evfile}"
                    )

                if (
                    onset < 0
                    or onset + length > dur + 2
                ):
                    raise RuntimeError(
                        f"Seizure outside recording: {evfile}"
                    )

                seizures.append({
                    "begin": elapsed + onset,
                    "end": elapsed + onset + length,
                    "run": n,
                })

        runs.append(run)
        elapsed += dur

    seizures.sort(
        key=lambda s: (
            s["begin"],
            s["end"],
        )
    )

    return runs, seizures


def plan_patient(patient):
    runs, seizures = intervals_for_patient(
        patient
    )

    if len(seizures) < 2:
        return (
            None,
            f"Only {len(seizures)} annotated seizures",
        )

    first = seizures[0]

    end_index = next(
        i
        for i, run in enumerate(runs)
        if run["number"] == first["run"]
    )

    personal_runs = runs[
        :end_index + 1
    ]

    side = runs[end_index]["side"]

    if any(
        run["side"] != side
        for run in personal_runs
    ):
        return (
            None,
            "Electrode side changed "
            "in personalization period",
        )

    # At k=1, only the first seizure is used for personalization.
    # Any other seizures in the personalization recording are masked.
    # The protocol's gap starts after that first personalization seizure.
    cutoff = first["end"] + GAP_SECONDS

    # Score WHOLE later recordings only: exclude runs that start before
    # the cutoff, even if they extend beyond it. This avoids partial runs.
    later_runs = [
        run
        for run in runs[end_index + 1:]
        if run["start"] >= cutoff - 1e-6
    ]

    if not later_runs:
        return (
            None,
            "No complete later recording "
            "starts after the 6-hour gap",
        )

    if any(
        run["side"] != side
        for run in later_runs
    ):
        return (
            None,
            "Electrode side differs "
            "in evaluation recordings",
        )

    later_set = {
        run["number"]
        for run in later_runs
    }

    later_seizures = [
        s
        for s in seizures
        if s["run"] in later_set
        and s["begin"] >= cutoff
    ]

    if not later_seizures:
        return (
            None,
            "No post-gap test seizure",
        )

    extra = [
        s
        for s in seizures[1:]
        if (
            s["begin"]
            < personal_runs[-1]["end"]
        )
    ]

    plan = {
        "patient": patient,
        "first": first,
        "extra": extra,
        "personal_runs": personal_runs,
        "later_runs": later_runs,
        "side": side,
        "later_seizures": len(
            later_seizures
        ),
        "cutoff": cutoff,
    }

    return plan, None


def load_personalization(plan):
    xx = []
    yy = []

    first = plan["first"]

    totalp = 0
    totaln = 0

    for run in plan["personal_runs"]:
        columns = (
            COLS
            + [
                "label",
                "window_start_sec",
                "window_end_sec",
            ]
        )

        for batch in batches(
            [run["features"]],
            columns,
        ):
            data = batch.to_pydict()

            y = np.asarray(
                data["label"]
            )

            start = (
                np.asarray(
                    data["window_start_sec"],
                    dtype=np.float64,
                )
                + run["start"]
            )

            end = (
                np.asarray(
                    data["window_end_sec"],
                    dtype=np.float64,
                )
                + run["start"]
            )

            # The written pilot protocol allows background through the
            # end of the recording containing seizure k. Later seizures in
            # that recording are masked below; no test run is used here.
            include = (
                (y == 0)
                | (
                    (y == 1)
                    & (
                        start
                        >= first["begin"]
                    )
                    & (
                        end
                        <= first["end"]
                    )
                )
            )

            for extra in plan["extra"]:
                include &= ~(
                    (
                        start
                        < extra["end"]
                        + MASK_MARGIN
                    )
                    & (
                        end
                        > extra["begin"]
                        - MASK_MARGIN
                    )
                )

            if not np.any(include):
                continue

            x = np.column_stack([
                np.asarray(
                    data[c],
                    dtype=np.float32,
                )[include]
                for c in COLS
            ])

            x[~np.isfinite(x)] = np.nan

            yi = y[include].astype(
                np.uint8
            )

            xx.append(x)
            yy.append(yi)

            totalp += int(
                np.count_nonzero(
                    yi == 1
                )
            )

            totaln += int(
                np.count_nonzero(
                    yi == 0
                )
            )

    if totalp == 0 or totaln == 0:
        raise RuntimeError(
            "No usable k=1 seizure or "
            "background windows for "
            f"{plan['patient']}"
        )

    return (
        np.concatenate(xx),
        np.concatenate(yy),
        totalp,
        totaln,
    )


def weights(y, total=1.0):
    npos = np.count_nonzero(y == 1)
    nneg = np.count_nonzero(y == 0)

    if not npos or not nneg:
        raise RuntimeError(
            "Cannot balance one-class labels"
        )

    return np.where(
        y == 1,
        total / (2 * npos),
        total / (2 * nneg),
    ).astype(np.float64)


def new_model():
    return lgb.LGBMClassifier(
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        colsample_bytree=0.9,
        random_state=SEED,
        n_jobs=4,
        verbosity=-1,
    )


def evaluation(
    plan,
    generic,
    personalized,
):
    truth = []
    generic_scores = []
    personal_scores = []

    for run in plan["later_runs"]:
        # Guard against accidental changes to the period-selection rule.
        if run["start"] < plan["cutoff"] - 1e-6:
            raise RuntimeError(
                "Partial or pre-gap test recording selected: "
                f"run-{run['number']}"
            )
        for batch in batches(
            [run["features"]],
            COLS + ["label"],
        ):
            x, y = extract_xy(batch)

            if len(y) == 0:
                continue

            truth.append(y)

            generic_scores.append(
                generic.predict_proba(
                    x
                )[:, 1]
            )

            personal_scores.append(
                personalized.predict_proba(
                    x
                )[:, 1]
            )

    if not truth:
        return None

    y = np.concatenate(truth)

    if len(np.unique(y)) != 2:
        return None

    pg = np.concatenate(
        generic_scores
    )

    pp = np.concatenate(
        personal_scores
    )

    ag = float(
        roc_auc_score(y, pg)
    )

    ap = float(
        roc_auc_score(y, pp)
    )

    return {
        "generic_auc": ag,
        "personal_auc": ap,
        "gain_auc": ap - ag,
        "test_windows": int(len(y)),
        "test_positive_windows": int(
            np.count_nonzero(y)
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=29,
        help="Number of Group B patients to attempt",
    )
    parser.add_argument(
        "--primary-ids",
        type=Path,
        help="CSV with 'patient' column, or text file of 43 primary IDs",
    )
    parser.add_argument(
        "--run-starts-csv",
        type=Path,
        help="Optional patient,run,start_time manifest for chronology audit",
    )
    args = parser.parse_args()

    if not 1 <= args.limit <= len(B):
        parser.error(
            "--limit must be between 1 and 29"
        )

    primary_check = (
        read_primary_ids(args.primary_ids)
        if args.primary_ids is not None
        else {"status": "not_supplied_to_this_run", "primary_n": 43}
    )
    global RUN_START_MANIFEST
    RUN_START_MANIFEST = (
        load_run_start_manifest(args.run_starts_csv)
        if args.run_starts_csv is not None
        else None
    )
    index = make_index()

    print(
        "EXPLORATORY Group A generic "
        "-> Group B k=1 personalization",
        flush=True,
    )

    print(
        "Primary cohort:", primary_check["status"],
        "(43 expected); no primary patient is separately scored.",
        flush=True,
    )
    print(
        "Run order audit:",
        "timestamp manifest" if RUN_START_MANIFEST is not None
        else "numeric run order (no independent timestamp manifest)",
        flush=True,
    )

    print(
        "Parsing annotations and "
        "preparing k=1 periods...",
        flush=True,
    )

    plans = []
    skipped = []

    for patient in B[:args.limit]:
        plan, reason = plan_patient(
            patient
        )

        if plan is None:
            skipped.append({
                "patient": patient,
                "reason": reason,
            })

            print(
                f"SKIP {patient}: {reason}",
                flush=True,
            )

        else:
            plans.append(plan)

            print(
                f"ELIGIBLE {patient}: "
                f"{len(plan['personal_runs'])} "
                f"earlier runs; "
                f"{len(plan['later_runs'])} "
                f"later runs; "
                f"{plan['later_seizures']} "
                f"later seizures",
                flush=True,
            )

    if not plans:
        raise SystemExit(
            "No eligible Group B patients "
            "in this selection."
        )

    xg, yg = get_generic_training(
        index
    )

    gw = weights(
        yg,
        total=1.0,
    )

    model_g = new_model()

    model_g.fit(
        xg,
        yg,
        sample_weight=gw,
        feature_name=COLS,
    )

    results = []

    for i, plan in enumerate(
        plans,
        1,
    ):
        patient = plan["patient"]

        print(
            f"\n[{i}/{len(plans)}] "
            f"Personalizing {patient}...",
            flush=True,
        )

        xp, yp, pos, neg = (
            load_personalization(plan)
        )

        pw = weights(
            yp,
            total=PATIENT_WEIGHT,
        )

        both_x = np.concatenate(
            [xg, xp],
            axis=0,
        )

        both_y = np.concatenate(
            [yg, yp],
            axis=0,
        )

        both_w = np.concatenate(
            [gw, pw],
            axis=0,
        )

        model_p = new_model()

        model_p.fit(
            both_x,
            both_y,
            sample_weight=both_w,
            feature_name=COLS,
        )

        del xp, yp, pw
        del both_x, both_y, both_w

        metric = evaluation(
            plan,
            model_g,
            model_p,
        )

        if metric is None:
            skipped.append({
                "patient": patient,
                "reason": (
                    "Post-gap feature labels "
                    "do not include both classes"
                ),
            })

            print(
                f"SKIP {patient}: "
                "No two-class evaluation",
                flush=True,
            )

            continue

        result = {
            "patient": patient,
            "personal_positive_windows": pos,
            "personal_background_windows": neg,
            "test_seizures": (
                plan["later_seizures"]
            ),
            **metric,
        }

        results.append(result)

        print(
            f"{patient}: "
            f"generic="
            f"{metric['generic_auc']:.4f} "
            f"personal="
            f"{metric['personal_auc']:.4f} "
            f"gain="
            f"{metric['gain_auc']:+.4f}",
            flush=True,
        )

    if not results:
        raise SystemExit(
            "No evaluable patient results."
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        results
    ).to_csv(
        OUTPUT / "k1_patient_results.csv",
        index=False,
    )

    model_g.booster_.save_model(
        str(
            OUTPUT
            / "group_A_generic_model.txt"
        )
    )

    gains = np.asarray([
        row["gain_auc"]
        for row in results
    ])

    summary = {
        "status": (
            "exploratory_pilot"
        ),
        "created_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
        "group_A_training_patients": (
            list(A)
        ),
        "group_B_attempted": (
            list(B[:args.limit])
        ),
        "evaluated_n": len(results),
        "skipped": skipped,
        "mean_per_patient_auroc_gain": (
            float(gains.mean())
        ),
        "median_per_patient_auroc_gain": (
            float(np.median(gains))
        ),
        "n_positive_gains": int(
            np.count_nonzero(
                gains > 0
            )
        ),
        "gap_recorded_hours": 6,
        "gap_anchor": "end of first (k=1) personalization seizure",
        "test_recording_rule": "whole later runs starting at or after the 6h cutoff",
        "no_partial_test_recordings": True,
        "cohort_and_evaluation": (
            "Group A training only; "
            "Group B excluded from "
            "generic training"
        ),
        "patient_augmentation": (
            "First seizure and earlier "
            "background recordings; "
            "extra seizure masking 60 s"
        ),
        "background_per_seizure": (
            BACKGROUND_PER_SEIZURE
        ),
        "patient_total_weight_relative_to_generic": (
            PATIENT_WEIGHT
        ),
        "primary_cohort_check": primary_check,
        "run_order": (
            "verified_with_timestamp_manifest"
            if RUN_START_MANIFEST is not None
            else "numeric_run_order_without_timestamp_audit"
        ),
        "patient_background_rule": (
            "through_end_of_recording_containing_first_seizure; "
            "later_seizures_masked"
        ),
        "QC_and_labels": (
            "PRELIMINARY; not frozen"
        ),
        "task2_comparison": (
            "Not directly comparable; "
            "generic model trained on "
            "Group A only"
        ),
    }

    (
        OUTPUT / "k1_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        "\nTASK 3 EXPLORATORY "
        "k=1 COMPLETE",
        flush=True,
    )

    print(
        f"Evaluated {len(results)} "
        f"patients; "
        f"skipped {len(skipped)}",
        flush=True,
    )

    print(
        "Mean per-patient AUROC gain: "
        f"{gains.mean():+.4f}",
        flush=True,
    )

    print(
        "Median per-patient AUROC gain: "
        f"{np.median(gains):+.4f}",
        flush=True,
    )

    print(
        f"Saved results to: {OUTPUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
