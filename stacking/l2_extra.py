"""v4 stack (GPU LR, same objective as sklearn C=0.01) plus extra raw columns from pool/lmx_*.npz.
Nested outer CV seeds 7,8,9, all sets scored on the same folds as the plain stack.
Usage: python l2_extra.py <set,...>   sets: name=tag:col|col+tag:col...  (e.g. dvs=dv:llr_std|lse_mean)
       a col of 'F' means all field* columns of that tag."""

import json
import sys
import time

import numpy as np
import torch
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
dev = "cuda"
std = lambda Z: (Z - Z.mean(0)) / Z.std(0)
XL = torch.tensor(std(X0), device=dev, dtype=torch.float32)
Y = torch.tensor(yv, device=dev, dtype=torch.float32)
LMX = {t: np.load(P / f"lmx_{t}.npz") for t in ("dv", "mj")}


def extra(spec):
    out = []
    for part in spec.split("+"):
        t, cs = part.split(":")
        cols = list(LMX[t]["cols"])
        for c in cs.split("|"):
            idx = [j for j, n in enumerate(cols) if n.startswith("field")] if c == "F" else [cols.index(c)]
            out.append(LMX[t]["oof"][:, idx])
    return torch.tensor(std(np.column_stack(out)), device=dev, dtype=torch.float32)


def fit_lr(X, Y, C=float(__import__("os").environ.get("C", 0.03))):
    n, d = X.shape
    b = torch.zeros(d + 1, device=dev, dtype=X.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=1, max_iter=1000, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ b[:-1] + b[-1]
        loss = (C * torch.nn.functional.binary_cross_entropy_with_logits(z, Y, reduction="sum")
                + 0.5 * (b[:-1] ** 2).sum()) / n
        loss.backward()
        return loss

    opt.step(closure)
    bb = b.detach()
    return lambda Z: Z @ bb[:-1] + bb[-1]


sets = {"base": XL}
for s in sys.argv[1].split(","):
    k, spec = s.split("=")
    sets[k] = torch.cat([XL, extra(spec)], 1)
res = {k: [] for k in sets}
t0 = time.time()
for seed in [7, 8, 9]:
    oof = {k: np.zeros(len(yv)) for k in sets}
    for a, v in StratifiedKFold(5, shuffle=True, random_state=seed).split(X0, yv):
        a_t, v_t = torch.tensor(a, device=dev), torch.tensor(v, device=dev)
        for k, X in sets.items():
            oof[k][v] = fit_lr(X[a_t], Y[a_t])(X[v_t]).cpu().numpy()
    for k in sets:
        res[k].append(roc_auc_score(yv, oof[k]))
    print(f"seed {seed} ({time.time() - t0:.0f}s): base {res['base'][-1]:.6f} | " +
          " ".join(f"{k}:{res[k][-1] - res['base'][-1]:+.6f}" for k in sets if k != "base"), flush=True)
for k in sets:
    d = np.array(res[k]) - np.array(res["base"])
    print(f"{k:8s} {np.mean(res[k]):.6f}  {d.mean():+.6f} (per seed {np.round(d, 6).tolist()})")
