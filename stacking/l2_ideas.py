"""Batch of stacker ideas on the v4 member set, with a GPU logistic regression (same objective as sklearn's
C-penalised LR). Nested outer CV, seeds 7,8,9; every idea is scored on the same folds as the plain LR.
Ideas: probit inputs, random-subspace bagging, top-region specialist (re-ranks only the top q rows),
disagreement features, hard-negative reweighting.
Usage: python l2_ideas.py <idea,...>   (ideas: base probit bag top03 top10 top30 dis hn1 hn3)"""

import json
import time
import sys

import numpy as np
import torch
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ROOT, load

P = ROOT / "pool"
_, y, _ = load()
yv = y.values
info = json.load(open(P / "pool_names.json"))
names = list(info)
ex = ("am:sameer_glm10f", "me:mlpte_s3", "dh:")
keep = [i for i, n in enumerate(names) if not n.startswith(ex)]
best = max(info[names[i]] for i in keep)
keep = sorted([i for i in keep if info[names[i]] >= best - 0.008], key=lambda i: -info[names[i]])
O = np.load(P / "pool_oof.npy", mmap_mode="r")
X0 = np.asarray(O[:, keep], dtype=np.float64)
C_ = np.corrcoef(X0.T)
sel = []
for a in range(len(keep)):
    if all(C_[a, b] < 0.99995 for b in sel):
        sel.append(a)
X0 = X0[:, sel]
print("members", X0.shape[1], flush=True)
dev = "cuda"
std = lambda Z: (Z - Z.mean(0)) / Z.std(0)
XL = torch.tensor(std(X0), device=dev, dtype=torch.float32)
XP = torch.tensor(std(norm.ppf(1 / (1 + np.exp(-X0)))), device=dev, dtype=torch.float32)
Y = torch.tensor(yv, device=dev, dtype=torch.float32)


def fit_lr(X, Y, C=0.01, w=None):
    """argmin C*sum(w*logloss) + 0.5|beta|^2 (intercept free); returns predict fn."""
    n, d = X.shape
    w = torch.ones(n, device=dev, dtype=X.dtype) if w is None else w
    b = torch.zeros(d + 1, device=dev, dtype=X.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")
    sc = 1.0 / n

    def closure():
        opt.zero_grad()
        z = X @ b[:-1] + b[-1]
        loss = sc * (C * (w * torch.nn.functional.binary_cross_entropy_with_logits(z, Y, reduction="none")).sum()
                     + 0.5 * (b[:-1] ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    bb = b.detach()
    return lambda Z: Z @ bb[:-1] + bb[-1]


def splice(base_v, spec_v, thr):
    """rows with base >= thr re-ordered by the specialist, kept above all others."""
    out = base_v.clone()
    m = base_v >= thr
    if m.any():
        s = spec_v[m]
        out[m] = thr + 1e3 + (s - s.min())
    return out


def run(idea, a, v):
    a_t, v_t = torch.tensor(a, device=dev), torch.tensor(v, device=dev)
    if idea == "probit":
        return fit_lr(XP[a_t], Y[a_t])(XP[v_t])
    base = fit_lr(XL[a_t], Y[a_t])
    bv = base(XL[v_t])
    if idea == "base":
        return bv
    if idea == "bag":
        g = torch.Generator().manual_seed(int(a[0]))
        d = XL.shape[1]
        acc = torch.zeros(len(v), device=dev, dtype=XL.dtype)
        for _ in range(30):
            cols = torch.randperm(d, generator=g)[: d // 2].to(dev)
            f = fit_lr(XL[a_t][:, cols], Y[a_t], C=0.02)
            z = f(XL[v_t][:, cols])
            acc += (z - z.mean()) / z.std()
        return acc
    if idea.startswith("top"):
        q = int(idea[3:]) / 100
        ba = base(XL[a_t])
        thr = torch.quantile(ba, 1 - q)
        m = ba >= thr
        spec = fit_lr(XL[a_t][m], Y[a_t][m], C=0.01)
        return splice(bv, spec(XL[v_t]), thr)
    if idea == "dis":
        def feats(Z):
            s = Z.std(1, keepdim=True)
            mu = Z.mean(1, keepdim=True)
            return torch.cat([Z, s, s * mu, Z.max(1, keepdim=True)[0] - Z.min(1, keepdim=True)[0]], 1)
        Fa, Fv = feats(XL[a_t]), feats(XL[v_t])
        m_, s_ = Fa.mean(0), Fa.std(0)
        return fit_lr((Fa - m_) / s_, Y[a_t])((Fv - m_) / s_)
    if idea.startswith("hn"):
        alpha = float(idea[2:])
        ba = base(XL[a_t])
        thr = torch.quantile(ba, 0.8)
        w = 1 + alpha * ((ba >= thr) & (Y[a_t] == 0)).float()
        return fit_lr(XL[a_t], Y[a_t], w=w)(XL[v_t])
    raise ValueError(idea)


ideas = sys.argv[1].split(",")
if "base" not in ideas:
    ideas = ["base"] + ideas
res = {k: [] for k in ideas}
for seed in [7, 8, 9]:
    oof = {k: np.zeros(len(yv)) for k in ideas}
    for a, v in StratifiedKFold(5, shuffle=True, random_state=seed).split(X0, yv):
        for k in ideas:
            t = time.time()
            oof[k][v] = run(k, a, v).cpu().numpy()
            print(f"  {k} {time.time() - t:.1f}s", flush=True)
    for k in ideas:
        res[k].append(roc_auc_score(yv, oof[k]))
    print(f"seed {seed}: base {res['base'][-1]:.6f} | " +
          " ".join(f"{k}:{res[k][-1] - res['base'][-1]:+.6f}" for k in ideas if k != "base"), flush=True)
for k in ideas:
    d = np.array(res[k]) - np.array(res["base"])
    print(f"{k:8s} {np.mean(res[k]):.6f}  {d.mean():+.6f} (per seed {np.round(d, 6).tolist()})")
