"""The RAM savings (Colab runtimes have ~12.7 GB) leave the numbers as they were.

The streaming practice run was killed for memory at sub-008 (410,552 windows): scoring made float64
copies of a whole patient, fine_tune copied generic + patient data twice on the CPU, and the
previous patient and generic set were still held while the next were loaded. Now scoring runs in row
blocks, each fine-tune part goes to the device separately, and embeddings stay float16 (as stored)
until a small piece is cast. tests/test_stream.py checks the whole pipeline end to end.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import personalize as PZ  # noqa: E402
import probe as P  # noqa: E402
import personalize_strong as PS  # noqa: E402

RNG = np.random.default_rng(0)
PROBE = {"mean": RNG.standard_normal(800).tolist(), "scale": (RNG.random(800) + .5).tolist(),
         "coef": (RNG.standard_normal(800) * .05).tolist(), "intercept": -1.3}


def old_score(probe, X):
    z = (X - np.asarray(probe["mean"])) / np.asarray(probe["scale"])
    return 1 / (1 + np.exp(-(z @ np.asarray(probe["coef"]) + probe["intercept"])))


def old_fine_tune(probe, X_g, y_g, w_g, X_p, y_p, w_p, lr, epochs, batch=4096, seed=0):
    """fine_tune before the change (CPU path), kept here as the reference."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mean = torch.tensor(probe["mean"], dtype=torch.float32)
    scale = torch.tensor(probe["scale"], dtype=torch.float32)
    X = torch.from_numpy(np.concatenate([X_g, X_p]).astype(np.float32))
    y = torch.from_numpy(np.r_[y_g, y_p].astype(np.float32))
    sw = torch.from_numpy(np.r_[w_g, w_p].astype(np.float32))
    coef = torch.tensor(probe["coef"], dtype=torch.float32, requires_grad=True)
    bias = torch.tensor(probe["intercept"], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([coef, bias], lr=lr)
    total = sw.sum()
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), batch):
            b = order[i:i + batch]
            logits = ((X[b] - mean) / scale) @ coef + bias
            per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[b], reduction="none")
            loss = (sw[b] * per).sum() / sw[b].sum() + 0.5 * (coef @ coef) / total
            opt.zero_grad()
            loss.backward()
            opt.step()
    return coef.detach().tolist(), float(bias.detach())


def test_block_scoring_of_float16_embeddings_matches_the_old_float32_scores():
    X16 = (RNG.standard_normal((150_000, 800)) * 3).astype(np.float16)
    ref = old_score(PROBE, X16.astype(np.float32))
    for chunk in (65536, 1000):
        s = P.score(PROBE, X16, chunk)
        # float64 rounding residue only (the old code already varies this much with a row's neighbours);
        # the stored float32 scores are identical
        assert np.abs(s - ref).max() < 1e-12
        assert np.array_equal(s.astype(np.float32), ref.astype(np.float32))
    assert P.score(PROBE, X16[:0]).shape == (0,)


def test_fine_tune_on_float16_patient_windows_matches_the_old_code_exactly():
    X_g = (RNG.standard_normal((20_000, 800))).astype(np.float16).astype(np.float32)
    X_p = (RNG.standard_normal((6_000, 800))).astype(np.float16)
    y_g, y_p = (RNG.random(20_000) < .1).astype(float), (RNG.random(6_000) < .2).astype(float)
    w_g, w_p = RNG.random(20_000), RNG.random(6_000)
    new = PZ.fine_tune(PROBE, X_g, y_g, w_g, X_p, y_p, w_p, 1e-3, 2)
    coef, bias = old_fine_tune(PROBE, X_g, y_g, w_g, X_p.astype(np.float32), y_p, w_p, 1e-3, 2)
    assert new["coef"] == coef and new["intercept"] == bias


def test_the_patient_is_loaded_once_kept_as_stored_and_released(tmp_path):
    emb = (RNG.standard_normal((50, 800))).astype(np.float16)
    np.savez(tmp_path / "sub-001.npz", emb=emb, run=np.ones(50, int), start_s=np.arange(50) * 2.0, label=np.zeros(50, int))
    study = PS.Study.__new__(PS.Study)  # only the patient cache is exercised
    study.args = SimpleNamespace(emb_all=tmp_path)
    study.runs = __import__("pandas").DataFrame({"patient": ["001"], "run": [1], "start_s": [0.0], "end_s": [100.0]})
    study._patient = (None, None)
    first = study.patient("001")
    assert first[0].dtype == np.float16 and np.array_equal(first[0], emb)
    assert study.patient("001") is first, "reloaded within one patient"
    study.release_patient()
    assert study._patient == (None, None)
