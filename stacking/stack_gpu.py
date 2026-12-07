"""Same as stack_pool.py but with a fully converged logistic regression (GPU L-BFGS, float64, same objective
C*sum(logloss) + 0.5|w|^2): sklearn's lbfgs stops after ~20 iterations at its default tol=1e-4, which turned out
to matter (converged fit is better). Wide logistic stack on the pool (logit-rank inputs). Honest score: outer 5-fold CV of the stacker,
repeated over seeds. Usage: python stack_pool.py [--exclude prefix,...] [--only prefix,...] [--C 0.01,0.03]
Writes pool/stackg<tag>_test.npy (fit on all train rows with the best C) and pool/stackg<tag>_oof.npy."""

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ROOT, load

ap = argparse.ArgumentParser()
ap.add_argument("--exclude", default="am:sameer_glm10f")
ap.add_argument("--only", default="")
ap.add_argument("--C", default="0.003,0.01,0.03,0.1")
ap.add_argument("--seeds", default="7,8,9")
ap.add_argument("--gap", type=float, default=0.008)
ap.add_argument("--tag", default="")
ap.add_argument("--center", type=int, default=0, help="1: penalise |w - m*1|^2 with m free (shrink toward an equal-weight blend)")
args = ap.parse_args()

P = ROOT / "pool"
_, y, _ = load()
info = json.load(open(P / "pool_names.json"))
names = list(info)
O, T = np.load(P / "pool_oof.npy"), np.load(P / "pool_test.npy")
ex = [e for e in args.exclude.split(",") if e]
only = [e for e in args.only.split(",") if e]
keep = [i for i, n in enumerate(names)
        if not any(n.startswith(e) for e in ex) and (not only or any(n.startswith(o) for o in only))]
best = max(info[names[i]] for i in keep)
keep = [i for i in keep if info[names[i]] >= best - args.gap]
# drop near-duplicates (corr of logit ranks > 0.99995), keeping the stronger member
keep.sort(key=lambda i: -info[names[i]])
C_ = np.corrcoef(O[:, keep].T)
sel = []
for a in range(len(keep)):
    if all(C_[a, b] < 0.99995 for b in sel):
        sel.append(a)
keep = [keep[a] for a in sel]
print(f"members used: {len(keep)}")
X, XT = O[:, keep], T[:, keep]
mu, sd = X.mean(0), X.std(0)
X, XT = (X - mu) / sd, (XT - mu) / sd

dev = __import__("os").environ.get("DEV", "cuda")  # DEV=cpu when the GPU is busy


class GLR:
    """Converged L2 logistic regression on the GPU (sklearn's objective)."""

    def __init__(self, C):
        self.C = C

    def fit(self, X, y):
        X = torch.tensor(X, device=dev, dtype=torch.float64)
        Y = torch.tensor(np.asarray(y), device=dev, dtype=torch.float64)
        n, d = X.shape
        b = torch.zeros(d + 2, device=dev, dtype=torch.float64, requires_grad=True)  # w, intercept, m
        opt = torch.optim.LBFGS([b], lr=1, max_iter=2000, tolerance_grad=1e-9, tolerance_change=1e-14,
                                history_size=30, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            w = b[:d] + (b[d + 1] if args.center else 0)
            z = X @ w + b[d]
            loss = (self.C * torch.nn.functional.binary_cross_entropy_with_logits(z, Y, reduction="sum")
                    + 0.5 * (b[:d] ** 2).sum()) / n
            loss.backward()
            return loss

        opt.step(closure)
        w = b.detach().cpu().numpy()
        self.coef_, self.intercept_ = w[None, :d] + (w[d + 1] if args.center else 0), w[d:d + 1]
        return self

    def decision_function(self, X):
        return X @ self.coef_[0] + self.intercept_[0]


res = {}
for C in [float(c) for c in args.C.split(",")]:
    scores = []
    for s in [int(v) for v in args.seeds.split(",")]:
        oof = np.zeros(len(y))
        for a, v in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            m = GLR(C).fit(X[a], y.values[a])
            oof[v] = m.decision_function(X[v])
        scores.append(roc_auc_score(y, oof))
        if s == int(args.seeds.split(",")[0]):
            res.setdefault("oof", {})[C] = oof
    res[C] = np.mean(scores)
    print(f"C={C}: nested stack AUC = {res[C]:.6f}  (seeds: {np.round(scores, 6).tolist()})", flush=True)
bC = max((c for c in res if isinstance(c, float)), key=lambda c: res[c])
m = GLR(bC).fit(X, y.values)
w = sorted(zip([names[i] for i in keep], m.coef_[0]), key=lambda t: -abs(t[1]))
print("top weights:", [(n, round(c, 3)) for n, c in w[:12]])
np.save(P / f"stackg{args.tag}_test.npy", m.decision_function(XT))
np.save(P / f"stackg{args.tag}_oof.npy", res["oof"][bC])
print(f"best C={bC} AUC={res[bC]:.6f}")
