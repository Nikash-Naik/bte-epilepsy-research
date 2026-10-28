# Access Log — SeizeIT2 time-ordered personalization study

**Repo:** Algoverse_Seizel (private)
**Dataset:** SeizeIT2, OpenNeuro ds005873 (BIDS). Licence: **[TBD — CC0 in dataset_description.json vs CC BY-NC-ND 4.0 in the paper; see entries on licence query]**
**Protocol status:** DRAFT, not frozen. Primary analysis (43 patients at k=3) has **not** been run.

## Rules for this log

1. Append-only. Never edit or delete a past row. If an entry was wrong, add a new row that corrects it.
2. One row per event: anything that touched the data, the pilot, the protocol, or an outside party.
3. The last column answers one question: did anyone view test-period data or outcomes for the primary (43-patient) cohort? If yes, say what and why. The protocol freeze is only meaningful if this stays "No" until after the freeze.
4. Times are US Central. Fill in `[...]` fields as soon as you know them. Do not guess.

## Log

| # | Date / time (CT) | Who | What was done / accessed | Version / source | Purpose | Primary-cohort test data or outcomes viewed? | Evidence (file, link, message) |
|---|------------------|-----|--------------------------|------------------|---------|----------------------------------------------|--------------------------------|
| 1 | 2026-10-24 [time] | Sindhya | Created private GitHub repo `Algoverse_Seizel`; cloned to local machine; set up `protocol/`, `splits/`, `code/`, `logs/`; created `draft` branch | github.com/Sindhya456/Algoverse_Seizel | Version control for protocol and code (no data stored in repo) | No | Repo page; first commit |
| 2 | [date] | [who] | Git sparse checkout of annotation files from the OpenNeuro mirror. **[Confirm exactly which files: events.tsv / participants.tsv / *_scans.tsv / JSON only? Any EDF?]** | github.com/OpenNeuroDatasets/ds005873 [commit hash: ___] | Read seizure annotations to count eligibility and plan splits | **[Confirm: were seizure times / counts per patient inspected? Were any primary-cohort test periods examined?]** | [file list, commit hash] |
| 3 | [date] | [pilot runner] | Week-1 pilot: k=1 personalization on 29 patients; sensitivity tests of background ratio (5/10/20), mask margin (30/60/120 s), patient weight (1/5/10/20); generic model for headroom | pilot.json (status: exploratory_pilot_complete) | Choose pilot-adjusted assumptions before freeze; estimate SD of gain for power | **No** (`primary_patients_evaluated: false`) | `protocol/pilot/pilot.json` |
| 4 | 2026-10-24 [time] | Sindhya | Received `pilot.json` and summary message from pilot runner. Recommended settings: background 10:1, mask margin 60 s, patient weight 1.0. Reported mean AUROC gain +0.016747, SD 0.077953, detectable effect 0.034300 (planned 43 patients) | pilot.json | Review settings for inclusion in frozen protocol | No | Message from [pilot runner], 2026-10-24 |
| 5 | [date sent] | Sindhya | Questions sent to Tanishq: (a) run numbers chronological/non-overlapping, acquisition time available? (b) licence in dataset_description.json; (c) sex counts from participants.tsv; (d) seizure count 883 (proposal) vs 886 (data paper); (e) status of `people_left.csv` | n/a | Resolve open items before freeze | No | `logs/msg_tanishq_[date].txt` |
| 6 | [date sent] | [who] | Email to SeizeIT2 authors: chronology of runs, whether a time-ordered personalization study is published/in press, governing licence. **[Mentor to confirm who sends.]** | n/a | Resolve open items before freeze | No | `logs/email_authors_[date].txt` |

## Known limitations carried over from the pilot

These come from `pilot.json` and must appear in `prereg.md`:

- Recording chronology unconfirmed (run order assumed to be time order).
- Raw EEG quality control incomplete.
- Pilot cohort overlap with the primary cohort unverified. **[Resolve before freeze: the proposal requires pilot patients to be outside the 43.]**
- Pilot sensitivity comparisons were evaluated on exploratory pilot data, not primary patients.
- Pilot SD comes from k=1; the primary endpoint is k=3.

## Open items

- [ ] Reply from Tanishq: chronology, licence, sex counts, seizure count
- [ ] Reply from authors: chronology, prior/in-press personalization work, licence
- [ ] `people_left.csv` from Tanishq
- [ ] Pilot/primary cohort overlap check
- [ ] Where the frozen protocol will be timestamped externally (team repo / hash emailed to mentor / OSF)
