"""Fast stacker lab: v8 member set on the GPU, exact ridge logistic regression by Newton (IRLS), nested outer CV.
Search seeds 7,8,9; CONFIRM seeds 101-105 are kept for candidates only (guards against picking noise)."""
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ROOT, load

P = ROOT / "pool"
dev = "cuda"
SEARCH, CONFIRM = [7, 8, 9], [101, 102, 103, 104, 105]
_, _y, _ = load()
yv = _y.values
Y = torch.tensor(yv, device=dev, dtype=torch.float32)


def members(ex=("am:sameer_glm10f", "me:mlpte_s3", "dh:"), gap=0.008, test=False):
    info = json.load(open(P / "pool_names.json"))
    names = list(info)
    keep = [i for i, n in enumerate(names) if not n.startswith(ex)]
    best = max(info[names[i]] for i in keep)
    keep = sorted([i for i in keep if info[names[i]] >= best - gap], key=lambda i: -info[names[i]])
    X = np.load(P / "pool_oof.npy", mmap_mode="r")[:, keep]
    C = np.corrcoef(X.T)
    sel = []
    for a in range(len(keep)):
        if all(C[a, b] < 0.99995 for b in sel):
            sel.append(a)
    cols = [keep[a] for a in sel]
    X = X[:, sel].astype(np.float32)
    mu, sd = X.mean(0), X.std(0)
    out = [(X - mu) / sd, [names[i] for i in cols], np.array([info[names[i]] for i in cols])]
    if test:
        out.append((np.load(P / "pool_test.npy", mmap_mode="r")[:, cols].astype(np.float32) - mu) / sd)
    return out


def std(Z):
    Z = np.asarray(Z, dtype=np.float64)
    return ((Z - Z.mean(0)) / (Z.std(0) + 1e-12)).astype(np.float32)


def newton(X, y, C=0.02, pen=None, off=None, w=None, iters=25, tol=1e-7):
    """argmin C*sum(w*logloss(X b + b0 + off)) + 0.5*sum(pen*b^2). X float32 on the GPU. Returns b (d+1, float64)."""
    n, d = X.shape
    pen = torch.ones(d, device=dev, dtype=torch.float64) if pen is None else pen.double()
    reg = torch.cat([pen / C, torch.zeros(1, device=dev, dtype=torch.float64)])
    b = torch.zeros(d + 1, device=dev, dtype=torch.float64)
    b[-1] = torch.logit(y.mean().double())

    def f(b):
        z = X @ b[:-1].float() + b[-1].float()
        z = z if off is None else z + off
        l = torch.nn.functional.softplus(z) - y * z
        l = l if w is None else l * w
        return z, l.double().sum() + 0.5 * (reg * b * b).sum()

    z, v = f(b)
    for _ in range(iters):
        p = torch.sigmoid(z)
        g, h = p - y, (p * (1 - p)).clamp_min(1e-9)
        if w is not None:
            g, h = g * w, h * w
        G = torch.cat([(X.T @ g).double(), g.double().sum()[None]]) + reg * b
        H = torch.zeros(d + 1, d + 1, device=dev, dtype=torch.float64)
        for i in range(0, n, 100000):
            xs = X[i:i + 100000]
            hs = h[i:i + 100000, None]
            xh = xs * hs
            H[:d, :d] += (xh.T @ xs).double()
            H[:d, d] += xh.sum(0).double()
        H[d, :d] = H[:d, d]
        H[d, d] = h.double().sum()
        step = torch.linalg.solve(H + torch.diag(reg + 1e-9), G)
        t = 1.0
        while True:
            z2, v2 = f(b - t * step)
            if v2 <= v or t < 1e-3:
                break
            t /= 2
        done = (v - v2) < tol * abs(v)
        b, z, v = b - t * step, z2, v2
        if done:
            break
    return b


def splits(seed):
    return StratifiedKFold(5, shuffle=True, random_state=seed).split(yv, yv)


def nested(fns, seeds=SEARCH, verbose=True):
    """fns: {name: f(a_idx, v_idx) -> score tensor on v}. First entry is the baseline."""
    res, oofs = {k: [] for k in fns}, {k: [] for k in fns}
    b0 = next(iter(fns))
    for s in seeds:
        oof = {k: np.zeros(len(yv)) for k in fns}
        for a, v in splits(s):
            at, vt = torch.tensor(a, device=dev), torch.tensor(v, device=dev)
            for k, f in fns.items():
                oof[k][v] = f(at, vt).float().cpu().numpy()
        for k in fns:
            res[k].append(roc_auc_score(yv, oof[k]))
            oofs[k].append(oof[k])
        if verbose:
            print(f"seed {s}: {b0} {res[b0][-1]:.6f} | " + " ".join(f"{k}:{res[k][-1]-res[b0][-1]:+.6f}" for k in fns if k != b0), flush=True)
    for k in fns:
        d = np.array(res[k]) - np.array(res[b0])
        print(f"  {k:14s} {np.mean(res[k]):.6f} {d.mean():+.6f} {np.round(d * 1e6).astype(int).tolist()}e-6", flush=True)
    return res, oofs
