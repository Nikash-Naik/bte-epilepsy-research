#!/usr/bin/env bash
# Week 3 end to end: w rehearsal -> scores for every configuration -> leak checks -> statistics -> figures.
# Run from seizeit2_personalization/ ONLY after prereg-v1.1 is tagged and every Section 14 gate is
# cleared. Every primary-patient step refuses to run without an existing tag.
#
# Frozen v1.1 settings (prereg_amendment_v1.1.md):
#   GENERIC_RULE  per-patient   (A8)
#   MONTAGE       --montage     (A4; run-wise montage feature, LightGBM only)
#   OVERLAP       earliest      (A3c; sub-055)
set -euo pipefail

TAG=prereg-v1.1
FEAT1=${FEAT1:?set FEAT1 to the first features/ folder}
FEAT2=${FEAT2:?set FEAT2 to the second features/ folder}
BG=${BG:?set BG to the background_subsample/ folder}
OUT=${OUT:?set OUT to a results folder outside the repo}
PY=${PY:-python}
GENERIC_RULE=${GENERIC_RULE:-per-patient}
MONTAGE=${MONTAGE---montage}
OVERLAP=${OVERLAP:-earliest}

git rev-parse "$TAG^{commit}" >/dev/null   # stop here if the tag does not exist
mkdir -p "$OUT"
STRICT=""; [ "$GENERIC_RULE" = strict ] && STRICT="--strict"
DATA="--features $FEAT1 $FEAT2 --background $BG --splits splits_exact \
      --recordings data_summary/recordings_exact.csv --seizures data_summary/seizures.csv \
      $STRICT $MONTAGE --overlap-rule $OVERLAP --prereg-tag $TAG"
SP="--recordings data_summary/recordings_exact.csv --splits splits_exact --allow-primary --prereg-tag $TAG"
AVG="--average other_patient=other_patient_s0,other_patient_s1"

# 0. Sealed w choice (amendment A4b). Never run select_w.py with --unseal before step 3 is done.
if [ -f "$OUT/w_selection.json" ] && [ -f "$OUT/w_rehearsal.csv" ]; then
  echo "reusing sealed w selection in $OUT (delete it to rerun the rehearsal)"
else
  $PY code/personalize.py rehearsal $DATA --out "$OUT/w_rehearsal.csv"
  $PY code/select_w.py --rehearsal "$OUT/w_rehearsal.csv" --splits splits_exact --out "$OUT/w_selection.json"
fi
W="--w-selection $OUT/w_selection.json"

# 1. Scores. name : k gap test_k
CONFIGS="primary_k3_g6:3:6:3 k1_g6:1:6:1 k5_g6:5:6:5 same_k1:1:6:5 same_k3:3:6:5 same_k5:5:6:5 k3_g12:3:12:3 k3_g24:3:24:3"
for c in $CONFIGS; do
  IFS=: read -r name k gap tk <<<"$c"
  if [ -f "$OUT/scores_${name}_meta.json" ]; then echo "reusing scores_$name"; continue; fi
  $PY code/personalize.py score $DATA $W --patients all --k "$k" --gap "$gap" --test-k "$tk" \
      --out "$OUT/scores_$name.csv.gz"
done

# 2. Leak check of every generic run's consumed windows (G1-G4).
MODE=$GENERIC_RULE
for c in $CONFIGS; do
  name=${c%%:*}
  $PY code/check_generic_runs.py --consumed "$OUT/scores_${name}_generic_consumed.csv.gz" --mode "$MODE" \
      --recordings data_summary/recordings_exact.csv --splits splits_exact --out "$OUT/leak_$name.json"
done

# 3. Statistics. Only the primary configuration has a confirmatory test.
$PY code/score_primary.py --scores "$OUT/scores_primary_k3_g6.csv.gz" --reference generic \
    --variants personalized background_only $AVG --confirmatory personalized --k 3 --gap 6 $SP \
    --label "PRIMARY: k=3, 6 h, feature model" --out "$OUT/primary.json"
for c in $CONFIGS; do
  IFS=: read -r name k gap tk <<<"$c"
  [ "$name" = primary_k3_g6 ] && continue
  $PY code/score_primary.py --scores "$OUT/scores_$name.csv.gz" --reference generic \
      --variants personalized background_only $AVG --k "$tk" --gap "$gap" --personalization-k "$k" $SP \
      --label "estimate only: $name" --out "$OUT/estimates_$name.json"
done

# 4. Figures: per-patient paired dots (primary), k-curves, gap sensitivity.
$PY code/plot_curves.py --x k --out "$OUT/figs/kcurve_auroc" \
    --panel "All eligible::$OUT/estimates_k1_g6.json,$OUT/primary.json,$OUT/estimates_k5_g6.json" \
    --panel "Same patients (k=5 test windows)::$OUT/estimates_same_k1.json,$OUT/estimates_same_k3.json,$OUT/estimates_same_k5.json"
$PY code/plot_curves.py --x gap --out "$OUT/figs/gap_auroc" \
    --panel "k = 3::$OUT/primary.json,$OUT/estimates_k3_g12.json,$OUT/estimates_k3_g24.json"
$PY code/plot_per_patient.py --result "$OUT/primary.json" --variant personalized --metric auroc --out "$OUT/figs/per_patient_k3_auroc"
$PY code/plot_per_patient.py --result "$OUT/primary.json" --variant personalized --metric auprc --out "$OUT/figs/per_patient_k3_auprc"
echo "done: $OUT/primary.json"
