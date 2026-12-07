"""Residual MLP stacker: converged LR (C=0.03) + a small MLP on the member logits whose output layer starts at 0,
trained with BCE on top of the frozen (or free) LR score. Same v4 members, nested outer CV seeds 7,8,9, baseline
LR on the same folds. GPU. Usage: python l2_mlp.py <cfg,...>  cfg = hidden:epochs:wd:lr[:free]"""

import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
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
XL = torch.tensor((X0 - X0.mean(0)) / X0.std(0), device=dev, dtype=torch.float32)
Y = torch.tensor(yv, device=dev, dtype=torch.float32)
del X0


def fit_lr(X, Y, C=0.03):
    n, d = X.shape
    b = torch.zeros(d + 1, device=dev, dtype=torch.float64, requires_grad=True)
    X64 = X.double()
    Y64 = Y.double()
    opt = torch.optim.LBFGS([b], lr=1, max_iter=2000, tolerance_grad=1e-9, tolerance_change=1e-14,
                            history_size=30, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X64 @ b[:-1] + b[-1]
        loss = (C * nn.functional.binary_cross_entropy_with_logits(z, Y64, reduction="sum")
                + 0.5 * (b[:-1] ** 2).sum()) / n
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach().float()


class Res(nn.Module):
    def __init__(self, d, h, b0, free):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        with torch.no_grad():
            self.lin.weight.copy_(b0[:-1][None])
            self.lin.bias.copy_(b0[-1:])
        self.lin.requires_grad_(free)
        self.net = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Dropout(0.1), nn.Linear(h, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return (self.lin(x) + self.net(x)).squeeze(1)


def run(cfg, a_t, v_t, b0, seed):
    p = cfg.split(":")
    h, ep, wd, lr = int(p[0]), int(p[1]), float(p[2]), float(p[3])
    free = len(p) > 4
    torch.manual_seed(seed)
    m = Res(XL.shape[1], h, b0, free).to(dev)
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=lr, weight_decay=wd)
    bs = 4096
    nb = (len(a_t) + bs - 1) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=ep * nb, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(ep):
        m.train()
        perm = a_t[torch.randperm(len(a_t), device=dev)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(m(XL[b]), Y[b]).backward()
            opt.step()
            sch.step()
    m.eval()
    with torch.no_grad():
        return m(XL[v_t])


cfgs = sys.argv[1].split(",")
res = {k: [] for k in ["lr"] + cfgs}
t0 = time.time()
for seed in [7, 8, 9]:
    oof = {k: np.zeros(len(yv)) for k in res}
    for a, v in StratifiedKFold(5, shuffle=True, random_state=seed).split(yv, yv):
        a_t, v_t = torch.tensor(a, device=dev), torch.tensor(v, device=dev)
        b0 = fit_lr(XL[a_t], Y[a_t])
        oof["lr"][v] = (XL[v_t] @ b0[:-1] + b0[-1]).cpu().numpy()
        for k in cfgs:
            oof[k][v] = run(k, a_t, v_t, b0, seed).cpu().numpy()
    for k in res:
        res[k].append(roc_auc_score(yv, oof[k]))
    print(f"seed {seed} ({time.time() - t0:.0f}s): lr {res['lr'][-1]:.6f} | " +
          " ".join(f"{k}:{res[k][-1] - res['lr'][-1]:+.6f}" for k in cfgs), flush=True)
for k in res:
    d = np.array(res[k]) - np.array(res["lr"])
    print(f"{k:16s} {np.mean(res[k]):.6f}  {d.mean():+.6f} (per seed {np.round(d, 6).tolist()})")
