"""Amendment v1.3 R2b: CBraMod personalization with the last transformer layer fine-tuned (exploratory).

Same 43 primary patients, k = 3, gap 6 h, windows, folds, donors, controls and weights (w from the sealed
A4b selection) as the v1.1 CBraMod run. The only change: personalization updates CBraMod's LAST encoder
layer and its output projection together with the linear probe (v1.1 updated the probe only). Learning
rate and epochs are chosen by the same nested rehearsal as v1.1 (grid lr {1e-5, 1e-4, 1e-3} x epochs {1, 5},
nested generic probes excluding the test and rehearsal folds, highest mean gain, ties to the smaller lr,
then fewer epochs), and the rehearsal table is sealed (settings and SHA-256 only are shown).

Efficiency (identical results): the first 11 of CBraMod's 12 frozen layers never change, so each window is
passed through them once and the output ("tokens", 2 x 2 x 200 = 800 values, float16 like the v1.1
embeddings) is cached; only the last layer runs during fine-tuning and scoring. The last layer is kept in
eval mode (dropout off), so a fit is deterministic given the seed.

Subcommands (Colab; notebooks/03_r2b_finetune.ipynb):
  tokens-sub  --raw-sub DIR --emb-sub DIR --out DIR            11-layer tokens of the 10:1 subsample (+ check)
  rehearse    --tok-sub DIR --emb-sub DIR --generic DIR --splits DIR --features DIR --raw-sub DIR
              --out DIR --tmp DIR --freeze-tag prereg-v1.1 --gates-cleared
  run         (same arguments as rehearse)                       the 43 patients with the chosen settings
Resumable: rehearsal rows and per-patient score files are on --out (Drive) and are skipped when present.
"""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import personalize as PZ  # noqa: E402
import personalize_strong as PS  # noqa: E402
import probe as P  # noqa: E402

K, GAP = 3, 6
# Grid fixed before any R2b score (amendment v1.3 R2b gate; access log row 68): v1.1 used lr {1e-4, 1e-3, 1e-2}
# for the probe alone; for a transformer layer 1e-2 collapsed the model in a CPU check on synthetic data, so
# the grid drops 1e-2 and adds 1e-5. Epochs as in v1.1.
LRS, EPOCHS = (1e-5, 1e-4, 1e-3), (1, 5)
AMENDMENT_TAG = "prereg-v1.3"
SCALE = 1 / 100  # CBraMod input in units of 100 uV (scripts/embed_windows.py)
BATCH, SEED = 4096, 0


# ---------------------------------------------------------------- model pieces
def load_model(device):
    from embed_windows import load_cbramod
    return load_cbramod(device)


class Tail:
    """CBraMod's last encoder layer + output projection, applied to cached 11-layer tokens (n x 800)."""

    def __init__(self, model):
        self.layer = copy.deepcopy(model.encoder.layers[-1])
        self.proj = copy.deepcopy(model.proj_out)
        self.layer.eval()
        self.proj.eval()

    def to(self, device):
        self.layer.to(device)
        self.proj.to(device)
        return self

    def parameters(self):
        return list(self.layer.parameters()) + list(self.proj.parameters())

    def __call__(self, tok):
        z = tok.reshape(len(tok), 2, 2, 200)
        return self.proj(self.layer(z, src_mask=None)).reshape(len(tok), -1)

    def state(self):
        return {"layer": copy.deepcopy(self.layer.state_dict()), "proj": copy.deepcopy(self.proj.state_dict())}

    def load(self, state):
        self.layer.load_state_dict(state["layer"])
        self.proj.load_state_dict(state["proj"])


def front(model, X, device, batch=1024):
    """11-layer tokens (float16, n x 800) of raw windows X (n x 2 x 400, uV, 200 Hz)."""
    import torch
    out = np.empty((len(X), 800), np.float16)
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + batch], dtype=np.float32) * SCALE).to(device)
            z = model.patch_embedding(model.rearrange(x), None)
            for layer in model.encoder.layers[:-1]:
                z = layer(z, src_mask=None)
            out[i:i + len(x)] = z.reshape(len(x), -1).float().cpu().numpy()
    return out


def score(tail, probe, tok, device, chunk=65536):
    """Seizure probability per window: tail -> standardize with the probe's mean/scale -> logistic."""
    import torch
    mean = torch.tensor(probe["mean"], dtype=torch.float32, device=device)
    scale = torch.tensor(probe["scale"], dtype=torch.float32, device=device)
    coef = torch.tensor(probe["coef"], dtype=torch.float32, device=device)
    out = np.empty(len(tok), np.float64)
    with torch.no_grad():
        for i in range(0, len(tok), chunk):
            t = torch.from_numpy(np.ascontiguousarray(tok[i:i + chunk])).to(device).float()
            logit = ((tail(t) - mean) / scale) @ coef + probe["intercept"]
            out[i:i + len(t)] = torch.sigmoid(logit.double()).cpu().numpy()
    return out


def fine_tune(tail0, probe, gen, Xp, yp, wp, lr, epochs, device):
    """Continue training tail + probe on generic plus patient tokens (Adam, weighted logistic loss + L2 on
    the probe as in src/personalize.py fine_tune). Returns {epoch: (tail_state, probe)} for each requested
    epoch count; snapshots of one run, so the 1-epoch fit equals a separate 1-epoch run."""
    import torch
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    Xg, yg, wg = gen
    tail = copy.deepcopy(tail0)
    for p_ in tail.parameters():
        p_.requires_grad_(True)
    mean = torch.tensor(probe["mean"], dtype=torch.float32, device=device)
    scale = torch.tensor(probe["scale"], dtype=torch.float32, device=device)
    X = torch.cat([Xg, torch.from_numpy(np.ascontiguousarray(Xp, dtype=np.float16)).to(device)]) if len(Xp) else Xg
    y = torch.cat([torch.from_numpy(yg.astype(np.float32)), torch.from_numpy(np.asarray(yp, np.float32))]).to(device)
    sw = torch.cat([torch.from_numpy(wg.astype(np.float32)), torch.from_numpy(np.asarray(wp, np.float32))]).to(device)
    coef = torch.tensor(probe["coef"], dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.tensor(probe["intercept"], dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam(tail.parameters() + [coef, bias], lr=lr)
    total = sw.sum()
    snaps = {}
    for ep in range(1, max(epochs) + 1):
        order = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), BATCH):
            b = order[i:i + BATCH].to(device)
            logits = ((tail(X[b].float()) - mean) / scale) @ coef + bias
            per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[b], reduction="none")
            loss = (sw[b] * per).sum() / sw[b].sum() + 0.5 * (coef @ coef) / total
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in epochs:
            snaps[ep] = (tail.state(), {"mean": probe["mean"], "scale": probe["scale"],
                                        "coef": coef.detach().cpu().tolist(), "intercept": float(bias.detach())})
    for p_ in tail.parameters():
        p_.requires_grad_(False)
    return snaps


def fitted(tail0, state):
    t = copy.deepcopy(tail0)
    t.load(state)
    return t


# ---------------------------------------------------------------- data
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


class Data:
    def __init__(self, args, device):
        import torch
        self.args, self.device = args, device
        ns = dict(emb_sub=args.emb_sub, emb_all=args.tmp / "unused", splits=args.splits, generic=args.generic,
                  out=args.out, patients="all", freeze_tag=args.freeze_tag, gates_cleared=args.gates_cleared,
                  gap=GAP, w_selection=PS.W_SELECTION, only=None, test_k=None)
        PS.require_allowed(SimpleNamespace(**ns))
        self.study = PS.Study(SimpleNamespace(**ns))
        self.study.sub = {}  # embeddings of the subsample are not needed here; tokens replace them
        self.cohort = self.study.cohort(K, GAP, K)
        assert len(self.cohort) == 43, f"expected the 43 primary patients, got {len(self.cohort)}"
        self.tok = {}
        for p in self.study.fold_of:
            d = np.load(args.tok_sub / f"sub-{p}.npz")
            self.tok[p] = (d["tok"], d["label"].astype(int), d["run"], d["start_s"])
        self.model = load_model(device)
        self.tail0 = Tail(self.model).to(device)
        self._gen = (None, None)
        self._pat = (None, None)
        self.torch = torch

    def generic(self, exclude: set):
        """Generic training tokens on the GPU (float16), labels and balanced weights; latest set cached."""
        if self._gen[0] != exclude:
            self._gen = (None, None)
            pats = sorted(p for p, f in self.study.fold_of.items() if f not in exclude)
            X = np.concatenate([self.tok[p][0] for p in pats])
            y = np.concatenate([self.tok[p][1] for p in pats])
            Xg = self.torch.from_numpy(X).to(self.device)
            self._gen = (exclude, (Xg, y, PZ.balanced_weights(y)))
        return self._gen[1]

    def patient(self, p):
        """(tokens, label, abs_s, run, start_s) of every window of patient p; exported once per session."""
        if self._pat[0] == p:
            return self._pat[1]
        self._pat = (None, None)
        path = self.args.tmp / "tok_all" / f"sub-{p}.npz"
        if not path.exists():
            import export_all_windows as EX
            import stream_all_windows as SA
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = Path(EX.export_patient_all(p, str(self.args.tmp / "raw_all"), feat_dir=str(self.args.features),
                                             tmp=str(self.args.tmp / "edf")))
            print(f"sub-{p}: exported, {SA.check_against_subsample(raw, self.args.raw_sub / f'sub-{p}.npz')}", flush=True)
            d = np.load(raw)
            t0 = time.time()
            tok = front(self.model, d["X"], self.device)
            np.savez(path.with_suffix(".tmp.npz"), tok=tok, run=d["run"], start_s=d["start_s"], label=d["label"])
            path.with_suffix(".tmp.npz").rename(path)
            print(f"sub-{p}: {len(tok)} windows tokenized in {time.time() - t0:.1f} s", flush=True)
            del d, tok
            raw.unlink()
        d = np.load(path)
        runs = self.study.runs[self.study.runs.patient == p]
        label = d["label"].astype(int)
        self._pat = (p, (d["tok"], label, PZ.absolute_start(d["run"], d["start_s"], runs), d["run"], d["start_s"]))
        return self._pat[1]

    def donor_seizures(self, donor):
        """The donor's first k seizures with usable windows (same rule as personalize_strong.Study)."""
        tok, label, run, start_s = self.tok[donor]
        runs, sz = self.study.runs[self.study.runs.patient == donor], self.study.sz[self.study.sz.patient == donor]
        abs_s = PZ.absolute_start(run, start_s, runs)
        ids = PZ.seizure_ids(abs_s, label, sz.sort_values("abs_onset_s"))
        used = [j for j in range(len(sz)) if (ids == j).any()][:K]
        assert len(used) == K, f"donor sub-{donor}: fewer than {K} usable seizures"
        keep = np.isin(ids, used)
        return tok[keep], np.searchsorted(used, ids[keep])


def patient_set(X, label, abs_s, per, w, gen_total):
    bg, seiz, ids = PZ.select_windows(abs_s, label, per)
    bg_w, sz_w = PZ.patient_weights(int(bg.sum()), ids[seiz], w, gen_total)
    Xp = X[np.r_[np.flatnonzero(bg), np.flatnonzero(seiz)]]
    yp = np.r_[np.zeros(bg.sum()), np.ones(seiz.sum())]
    wp = np.r_[np.full(bg.sum(), bg_w), sz_w]
    return Xp, yp, wp, bg, bg_w


# ---------------------------------------------------------------- commands
def tokens_sub(args) -> None:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    tail = Tail(model).to(device)
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.raw_sub.glob("sub-*.npz"))
    assert len(files) == 125, f"expected 125 raw subsample files, found {len(files)}"
    worst = 0.0
    for f in files:
        dest = args.out / f.name
        if dest.exists():
            continue
        d = np.load(f)
        tok = front(model, d["X"], device)
        np.savez(dest.with_suffix(".tmp.npz"), tok=tok, run=d["run"], start_s=d["start_s"], label=d["label"])
        dest.with_suffix(".tmp.npz").rename(dest)
        # check: last layer on cached tokens reproduces the frozen v1.1-style embedding of the same windows
        emb = np.load(args.emb_sub / f.name)["emb"].astype(np.float32)
        n = min(2048, len(tok))
        with torch.no_grad():
            e = tail(torch.from_numpy(tok[:n]).to(device).float()).cpu().numpy()
        diff = float(np.abs(e - emb[:n]).max() / (np.abs(emb[:n]).max() + 1e-9))
        worst = max(worst, diff)
        print(f"{f.stem}: {len(tok)} tokens, relative max |tail(tokens) - emb_sub| {diff:.2e}", flush=True)
    n_tok = sum(len(np.load(f)["label"]) for f in args.out.glob("sub-*.npz"))
    print(f"{len(list(args.out.glob('sub-*.npz')))} files, {n_tok:,} windows; worst relative difference {worst:.2e}")


def tag_commit(tag):
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{tag}^{{commit}}"], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"git tag {tag} not found.")
    return r.stdout.strip()


def rehearse(args) -> None:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag_commit(AMENDMENT_TAG)
    w_sel = json.loads(PS.W_SELECTION.read_text())
    assert w_sel.get("sealed"), "the A4b w selection must be sealed"
    w_of = {int(f): float(w) for f, w in w_sel["w_by_fold"].items()}
    D = Data(args, device)
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path, picks_path = args.out / "rehearsal_sealed_r2b.csv", args.out / args.settings_name
    lrs, grid = tuple(args.lrs or LRS), tuple(args.grid or LRS)
    done = set()
    if rows_path.exists():
        import pandas as pd
        prev = pd.read_csv(rows_path, dtype={"patient": str})
        done = set(zip(prev.test_fold, prev.patient, prev.lr, prev.epochs))
    new = not rows_path.exists()
    t_start = time.time()
    with open(rows_path, "a", newline="") as fh:
        out = csv.writer(fh)
        if new:
            out.writerow(["test_fold", "patient", "lr", "epochs", "w", "generic_auroc", "auroc", "gain", "seconds"])
        for i, p in enumerate(D.cohort, 1):
            g = D.study.fold_of[p]
            folds = [f for f in sorted(set(D.study.fold_of.values())) if f != g]
            if all((f, p, lr, e) in done for f in folds for lr in lrs for e in EPOCHS):
                print(f"[rehearsal {i}/43] sub-{p} already done", flush=True)
                continue
            X, label, abs_s, *_ = D.patient(p)
            per = D.study.periods(p, K, GAP)
            test = PZ.test_windows(abs_s, per)
            X_test, y_test = X[test], label[test]
            for f in folds:
                a, b = sorted((f, g))
                probe = P.load(args.generic / "nested" / f"excl{a}_{b}.json")
                base = auroc(y_test, score(D.tail0, probe, X_test, device))
                if base is None:
                    continue
                gen = D.generic({f, g})
                Xp, yp, wp, *_ = patient_set(X, label, abs_s, per, w_of[f], gen[2].sum())
                for lr in lrs:
                    if all((f, p, lr, e) in done for e in EPOCHS):
                        continue
                    t0 = time.time()
                    snaps = fine_tune(D.tail0, probe, gen, Xp, yp, wp, lr, EPOCHS, device)
                    for e, (state, pr) in snaps.items():
                        a_p = auroc(y_test, score(fitted(D.tail0, state), pr, X_test, device))
                        out.writerow([f, p, lr, e, w_of[f], base, a_p, a_p - base, round(time.time() - t0, 1)])
                    fh.flush()
            print(f"[rehearsal {i}/43] sub-{p} done ({time.time() - t_start:.0f}s)", flush=True)
    import pandas as pd
    rows = pd.read_csv(rows_path, dtype={"patient": str})
    rows = rows[rows.lr.isin(grid)]
    assert (rows.groupby(["test_fold", "patient"]).lr.nunique() == len(grid)).all(), "every pair needs every lr of --grid"
    picks = {}
    for f, r in rows.groupby("test_fold"):
        mean = r.groupby(["lr", "epochs", "w"])["gain"].mean().round(12).reset_index()
        best = mean.sort_values(["gain", "lr", "epochs"], ascending=[False, True, True]).iloc[0]
        picks[str(int(f))] = {"lr": float(best.lr), "epochs": int(best.epochs), "w": float(best.w),
                              "n_rehearsal_patients": int(r.patient.nunique())}
    sealed = {"k": K, "gap_h": GAP, "grid": {"lr": grid, "epochs": EPOCHS}, "trainable": "last encoder layer + proj_out + probe",
              "folds": picks, "rehearsal_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest()}
    picks_path.write_text(json.dumps(sealed, indent=2))
    print(json.dumps(sealed, indent=2))  # settings and SHA-256 only: gains stay sealed


def run(args) -> None:
    import pandas as pd
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amend = tag_commit(AMENDMENT_TAG)
    settings = json.loads((args.out / args.settings_name).read_text())
    D = Data(args, device)
    scores_dir = args.out / "scores" / f"k{K}_g{GAP}_t{K}{args.tag}"
    scores_dir.mkdir(parents=True, exist_ok=True)
    meta = {"amendment": "v1.3 R2b last-layer fine-tuning (exploratory)", "amendment_commit": amend,
            "code_commit": PS.code_commit(), "settings": settings, "patients": D.cohort}
    mpath = scores_dir / "cohort.json"
    if mpath.exists() and json.loads(mpath.read_text()) != meta:
        sys.exit(f"{scores_dir} was started under different code or settings: use a new --out folder.")
    mpath.write_text(json.dumps(meta, indent=2))
    t_start = time.time()
    for i, p in enumerate(D.cohort, 1):
        dest = scores_dir / f"sub-{p}.parquet"
        if dest.exists():
            print(f"[{i}/43] sub-{p} already done", flush=True)
            continue
        f = D.study.fold_of[p]
        s = settings["folds"][str(f)]
        probe = P.load(args.generic / f"fold{f}.json")
        gen = D.generic({f})
        X, label, abs_s, run_no, start_s = D.patient(p)
        per = D.study.periods(p, K, GAP)
        keep = PZ.test_windows(abs_s, per)
        assert 0 < label[keep].sum() < keep.sum(), f"sub-{p}: test period lacks both classes"
        X_test = X[keep]
        Xp, yp, wp, bg, bg_w = patient_set(X, label, abs_s, per, s["w"], gen[2].sum())
        variants = {"personalized": (Xp, yp, wp),
                    "background_only": (X[bg], np.zeros(bg.sum()), np.full(bg.sum(), bg_w))}
        for seed in (0, 1):
            donor = D.study.donors[(p, K, seed)]
            assert D.study.fold_of[donor] != f, "donor from the test patient's fold"
            X_d, id_d = D.donor_seizures(donor)
            variants[f"other_patient_s{seed}"] = (np.concatenate([X[bg], X_d]), np.r_[np.zeros(bg.sum()), np.ones(len(X_d))],
                                                  np.r_[np.full(bg.sum(), bg_w), PZ.donor_weights(id_d, s["w"], gen[2].sum())])
        sc = pd.DataFrame({"patient_id": f"sub-{p}", "run": run_no[keep], "start_s": start_s[keep], "label": label[keep],
                           "generic": score(D.tail0, probe, X_test, device).astype(np.float32)})
        for name, (xv, yv, wv) in variants.items():
            state, pr = fine_tune(D.tail0, probe, gen, xv, yv, wv, s["lr"], (s["epochs"],), device)[s["epochs"]]
            sc[name] = score(fitted(D.tail0, state), pr, X_test, device).astype(np.float32)
        sc.to_parquet(dest.with_suffix(".tmp"), index=False)
        dest.with_suffix(".tmp").rename(dest)
        (args.tmp / "tok_all" / f"sub-{p}.npz").unlink(missing_ok=True)  # free local disk once scored
        print(f"[{i}/43] sub-{p} done: {int(keep.sum())} test windows ({time.time() - t_start:.0f}s)", flush=True)
    allp = pd.concat([pd.read_parquet(scores_dir / f"sub-{p}.parquet") for p in D.cohort], ignore_index=True)
    allp.to_parquet(args.out / f"scores_k{K}_g{GAP}_t{K}{args.tag}.parquet", index=False)
    print(f"k{K}_g{GAP}_t{K}: {len(D.cohort)} patients, {len(allp):,} windows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokens-sub")
    for n in ("--raw-sub", "--emb-sub", "--out"):
        t.add_argument(n, type=Path, required=True)
    for name in ("rehearse", "run"):
        c = sub.add_parser(name)
        for n in ("--tok-sub", "--emb-sub", "--generic", "--splits", "--features", "--raw-sub", "--out", "--tmp"):
            c.add_argument(n, type=Path, required=True)
        c.add_argument("--freeze-tag", required=True)
        c.add_argument("--gates-cleared", action="store_true")
        c.add_argument("--settings-name", default="r2b_settings.json")
        c.add_argument("--lrs", type=float, nargs="+", help="rehearse: lrs to run (default the v1.3 grid)")
        c.add_argument("--grid", type=float, nargs="+", help="rehearse: lrs to choose from (default the v1.3 grid)")
        c.add_argument("--tag", default="", help="run: suffix of the scores folder/file (v1.5: _v15)")
    args = ap.parse_args()
    if args.cmd != "tokens-sub" and REPO in args.out.resolve().parents:
        sys.exit("--out must be outside the repository: scores are never committed.")
    {"tokens-sub": tokens_sub, "rehearse": rehearse, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
