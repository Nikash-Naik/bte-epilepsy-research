Personalized minus generic, per seizure type (k=3, 6 h; mean over patients with that type, 95% patient-bootstrap CI). Descriptive only.

These are **window-level estimates of each seizure type against background**: AUROC/AUPRC of that type's test seizure windows against all of the patient's test background windows. They are not event-level results and not comparisons between types. **A patient appears in every type group they have** (43 patients, 58 patient x type rows), so the groups overlap and no comparison between types is tested. Code, inputs and hashes: `seizure_types_k3_PROVENANCE.md`.


**AUROC**

| Seizure type | Patients | Seizure windows (feature / CBraMod) | Feature model | CBraMod | Same sign |
|---|---|---|---|---|---|
| focal aware | 14 | 11271 / 11271 | +0.035 [+0.009, +0.063] | +0.008 [-0.004, +0.018] | yes |
| focal impaired awareness | 25 | 7815 / 7815 | +0.039 [+0.002, +0.084] | -0.001 [-0.012, +0.009] | no |
| focal to bilateral tonic-clonic | 8 | 1450 / 1450 | +0.012 [-0.005, +0.027] | -0.003 [-0.011, +0.005] | no |
| focal unknown awareness | 10 | 1118 / 1118 | +0.006 [-0.121, +0.098] | -0.010 [-0.035, +0.013] | no |
| unknown onset | 1 | 52 / 52 | not summarized | not summarized |  |

**AUPRC**

| Seizure type | Patients | Seizure windows (feature / CBraMod) | Feature model | CBraMod | Same sign |
|---|---|---|---|---|---|
| focal aware | 14 | 11271 / 11271 | +0.020 [+0.003, +0.045] | +0.002 [+0.000, +0.005] | yes |
| focal impaired awareness | 25 | 7815 / 7815 | +0.075 [+0.033, +0.124] | +0.003 [-0.000, +0.007] | yes |
| focal to bilateral tonic-clonic | 8 | 1450 / 1450 | +0.062 [-0.010, +0.156] | +0.036 [-0.007, +0.086] | yes |
| focal unknown awareness | 10 | 1118 / 1118 | +0.005 [-0.001, +0.015] | -0.001 [-0.002, -0.000] | no |
| unknown onset | 1 | 52 / 52 | not summarized | not summarized |  |

Feature model: code a40d396, scores d78ddda1, seizures baa39494, test windows PASS
Total seizure windows: feature 21706 CBraMod 21706
