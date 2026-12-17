# Score-file checksum reconciliation (documented 2026-12-17)

The original Figure 7 manifest and inherited three-way manifest remain unchanged. They record different compressed SHA-256 values: expected `d78ddda1b3e93a163659744459ebcb9c47b604464dc7664a6457c2fd50375641`, actual `a78d2a65fd9029fc2ca06a602517c4948d030cfa645eca326464f952014da8ec`.

The current repository access log, row 67 (2026-12-01, Sindhya), records that these and the independent rerun decompress to identical CSV content, with SHA-256 prefix `156babcd1fd34c98`, and approves them as the same scores. Source: main at `6b874dd3c30655a9a18693a2fab8a1550514de84`, `seizeit2_personalization/logs/access_log.md`.

On 2026-12-17 the local archived actual gzip was independently hashed and decompressed: compressed SHA-256 `a78d2a65fd9029fc2ca06a602517c4948d030cfa645eca326464f952014da8ec`; decompressed SHA-256 `156babcd1fd34c988ab8e8268a3e5b7238c2a990dc2419cf540a20a8a4a33d45`. This matches the prefix in row 67. The pinned gzip and independent rerun were not independently available for this check. The compressed mismatch is preserved; content equivalence relies on the recorded team sign-off plus this independent check of the actual file. No raw prediction file is included here. Both saved patient-sweep gzip copies have SHA-256 `6076a9f1e9a2a9ce76fc5d7c173a036617cf77a06fc34f14c064e4ab057128b2`.
