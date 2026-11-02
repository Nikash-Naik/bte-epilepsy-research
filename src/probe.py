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


def score(probe: dict, X: np.ndarray) -> np.ndarray:
    """Seizure probability per window."""
    z = (X - np.asarray(probe["mean"])) / np.asarray(probe["scale"])
    return 1 / (1 + np.exp(-(z @ np.asarray(probe["coef"]) + probe["intercept"])))


def save(probe: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(probe))
    tmp.rename(path)


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())
