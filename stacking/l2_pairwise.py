"""Stacker trained for AUC: start from the logistic stack weights, then fine-tune with a sampled pairwise
ranking loss softplus(-(s_fraud - s_legit)) + ridge toward the logistic weights. Same members as stack v4.
Nested outer CV (seeds 7,8,9), baseline LR computed on the same folds. GPU.
Usage: python l2_pairwise.py <steps,...> <lam,...> [lr]"""

import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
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
X = np.asarray(O[:, keep])
C = np.corrcoef(X.T)
sel = []
for a in range(len(keep)):
    if all(C[a, b] < 0.99995 for b in sel):
        sel.append(a)
X = X[:, sel]
X = ((X - X.mean(0)) / X.std(0)).astype(np.float32)
print("members", X.shape[1], "fraud rate", yv.mean(), flush=True)
STEPS = [int(s) for s in sys.argv[1].split(",")]
LAMS = [float(s) for s in sys.argv[2].split(",")]
LR = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
dev = "cuda"
Xg = torch.tensor(X, device=dev)

res = {"lr": []}
res.update({(s, l): [] for s in STEPS for l in LAMS})
for seed in [7, 8, 9]:
    oof = {k: np.zeros(len(yv)) for k in res}
    for a, v in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, yv):
        m = LogisticRegression(C=0.01, max_iter=3000).fit(X[a], yv[a])
        w0 = torch.tensor(m.coef_[0], device=dev, dtype=torch.float32)
        oof["lr"][v] = X[v] @ m.coef_[0]
        pos = torch.tensor(a[yv[a] == 1], device=dev)
        neg = torch.tensor(a[yv[a] == 0], device=dev)
        Xv = Xg[torch.tensor(v, device=dev)]
        for lam in LAMS:
            w = w0.clone().requires_grad_(True)
            opt = torch.optim.Adam([w], lr=LR)
            g = torch.Generator(device=dev).manual_seed(seed)
            done = 0
            for s in sorted(STEPS):
                while done < s:
                    ip = pos[torch.randint(len(pos), (8192,), device=dev, generator=g)]
                    ineg = neg[torch.randint(len(neg), (8192,), device=dev, generator=g)]
                    d = (Xg[ip] - Xg[ineg]) @ w
                    loss = torch.nn.functional.softplus(-d).mean() + lam * ((w - w0) ** 2).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    done += 1
                with torch.no_grad():
                    oof[(s, lam)][v] = (Xv @ w).cpu().numpy()
    for k in res:
        res[k].append(roc_auc_score(yv, oof[k]))
    print(f"seed {seed}: lr {res['lr'][-1]:.6f} | " +
          " ".join(f"{k}:{res[k][-1] - res['lr'][-1]:+.6f}" for k in res if k != "lr"), flush=True)
for k in res:
    print(k, f"{np.mean(res[k]):.6f}", f"{np.mean(res[k]) - np.mean(res['lr']):+.6f}")
