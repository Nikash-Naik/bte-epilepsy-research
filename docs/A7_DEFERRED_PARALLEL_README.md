# A7 deferred-exact parallel calibration: code-only Git handoff (REVIEW ONLY)

**Purpose.** Sindhya can run *generic-training-only* folds 2–4 independently while Edward finishes fold 1. This handoff is versioned against Edward's real-data full-fold-0 parity PASS (Nov 14, 2026). Sindhya has authorized training-only Folds 1–4, including increased exact/bound search budgets where necessary, with final counts logged. It is **not** authorization to score protected Tₖ, merge new scientific rules, approve final cutoffs or bypass final review.

## What belongs in Git

Only `src/a7_checkpointed_diskbacked_deferred_review.py`, `src/a7_nonzero_certified_review.py`, the `scripts/a7_*` .py files in this handoff, `tests/test_a7_*` files, and this `docs/` evidence/configuration. No archives, Parquet, EDF, CSV containing patient results, caches, checkpoint JSONs, score files, private configuration or `.env` are bundled.

The five scientific sources are pinned in `docs/a7_deferred_source_pins_REVIEW_ONLY.json` (including the deferred engine's SHA-256 `0df6bb5380b206c8eb3b4acd9f98217cff0f756bfd0c5a53a970e94fc9fc1cd6`). `threshold_calibration.py`, `event_scorer.py`, and `alarm_postprocessing.py` must already exist with **exact** reviewed hashes. Do **not** overwrite them to force a match. Fail closed and resolve any discrepancy with the team.

## Local setup for Sindhya

1. Checkout the PR/merged commit and use the team's approved Python environment, including `numpy`, `pandas`, `pyarrow`, `numba`, and `psutil` (and `pytest` for tests). Run the synthetic and source guard tests before any real-data run:

   ```bash
   python -m pytest -q tests/test_a7_checkpointed_diskbacked_deferred_review.py tests/test_a7_deferred_source_guard.py
   ```

2. Ensure you have the *frozen* generic training score archive, the committed event-input SHA manifest, independent hours/QC audits, and the 125-member SHA verification receipt created using the bundled `scripts/a7_verify_team_event_hashes.py`. These are **not** in Git. Do not substitute held-out/test data.

   If a matching verification receipt has not already been produced on this machine, generate it from the committed team manifest and frozen generic archive (do not use protected test/Tₖ sources):

   ```bash
   python scripts/a7_verify_team_event_hashes.py \
     --team-manifest /path/to/seizeit2_personalization/validation/event_inputs_sha256.json \
     --archive /path/to/generic_trainfold_scores.zip \
     --out-report "$HOME/a7_sindhya_event_hashes_VERIFIED_REVIEW_ONLY.json"
   ```

3. Copy `docs/a7_parallel_config.example.json` to a **private file outside the repository**, e.g. `~/a7_parallel_config.json`. Set all absolute paths to your local copies. Create `out_root` outside the Git repository; never share or commit its contents. The team hash receipt must match *your own archive* and manifest.

4. For a specific fold, e.g. Fold 2, run:

   ```bash
   CFG="$HOME/a7_parallel_config.json"
   python scripts/a7_deferred_parallel_trainonly.py preprocess --fold 2 --config "$CFG"  # only if training cache absent
   python scripts/a7_deferred_parallel_trainonly.py verify --fold 2 --config "$CFG"
   python scripts/a7_deferred_parallel_trainonly.py prepare --fold 2 --config "$CFG"
   python scripts/a7_deferred_parallel_trainonly.py batch --fold 2 --config "$CFG" --batches 3 --max-exact 5000 --max-bound 50000
   python scripts/a7_deferred_parallel_trainonly.py status --fold 2 --config "$CFG"
   ```

   Repeat bounded `batch` calls until candidate CSV and manifest appear; then use `audit`. Repeat the above for folds 3–4, selecting a different fold, **never reusing another fold's checkpoint**:

   ```bash
   python scripts/a7_deferred_parallel_trainonly.py audit --fold 2 --config "$CFG"
   ```

   The `preprocess` step is needed only for a missing cache and intentionally fails if the cache exists. The `prepare` step also fails if its work directory exists. Never delete an incomplete work directory to bypass a failed input/provenance check. Use `status` and raise the problem.

5. Share (through an approved team channel) the per-fold final CSV, manifest and SHA-256s, minimality certificates, independent A6 recount logs, source/input hashes, exact/bound call counts, and evidence of unchanged training rules. These are **candidate outputs only**; Sindhya's spot-check and signoff are still required. A finished internal `audit` verifies the output hashes and an A6 recount, but it does not independently establish global minimality over all candidate ranks.

## Safety / limitations

- Only folds **2, 3, 4** are available in the parallel runner. Edward's Fold 1 stays in his own versioned, separate work directory.
- All input and output paths are explicit, and `out_root` is forbidden inside the repository. A protected Tₖ file is not an accepted argument.
- The runner verifies the exact five scientific source hashes and frozen archive/team receipt, and independently checks a fold's 100 training patients/row counts/hours before searching.
- The original Fold 0 report was reproduced in Edward's logs (3/3 exact cutoff/rank/alarm matches), **but only a parity-evidence record is committed here**, not the original Fold 0 artifacts. Sindhya should cross-check that evidence and all additional per-fold certificates. Do not treat the JSON file as a fresh independent parity computation.
- Resource budgets affect search completeness, not model/threshold rules. Search identity includes engine, scientific dependencies, candidate cache and team input hashes. Record actual budget and final call totals.
- `src` module files from this handoff are additive. If the PR base already contains any with differing content, do not overwrite. Resolve conflicts with the owner.
