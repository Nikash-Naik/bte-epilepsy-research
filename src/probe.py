"""The linear probe on frozen CBraMod embeddings, stored as plain numbers (JSON).

Generic fit = the day-3 configuration: StandardScaler + LogisticRegression(class_weight='balanced',
C=1, max_iter=2000). Saved as mean, scale, coef, intercept so personalization can start from it
(docs/decisions.md W2-2) and so a probe is small enough to commit to git.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fit_generic(X: np.ndarray, y: np.ndarray) -> dict:
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(scaler.transform(X), y)
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
            "n_iter": int(clf.n_iter_[0]), "converged": bool(clf.n_iter_[0] < 2000)}


def score(probe: dict, X: np.ndarray, chunk: int = 65536) -> np.ndarray:
    """Seizure probability per window.

    Computed in float64, a block of rows at a time: float64 copies of a whole patient's windows
    (2 GB and more) do not fit in a Colab runtime's RAM. Blocks change a score only by float64
    rounding (~1e-15, as the BLAS already does with a row's neighbours); float32 scores are unchanged.
    """
    mean, scale, coef = (np.asarray(probe[key], dtype=np.float64) for key in ("mean", "scale", "coef"))
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):
        z = (X[i:i + chunk] - mean) / scale
        out[i:i + chunk] = 1 / (1 + np.exp(-(z @ coef + probe["intercept"])))
    return out


def save(probe: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(probe))
    tmp.rename(path)


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())
