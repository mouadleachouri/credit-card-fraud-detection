"""MLP with embeddings (categoricals + quantile-binned numerics) + quantile-normalized numerics.
Usage: python train_nn.py <name> [json_params]"""

import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

from common import BOOL_COLS, CAT_COLS, NUM_COLS, folds, load, save

name = sys.argv[1]
P = dict(epochs=12, bs=2048, lr=2e-3, wd=1e-5, emb=8, hidden=256, drop=0.3, nbins=64, seeds=1)
P.update(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
dev = "cuda"

X, y, is_tr = load()
X = X.drop(columns=["id"])
# integer codes for categoricals and for quantile bins of numerics (fit on train+test, unsupervised)
codes = []
for c in CAT_COLS + BOOL_COLS:
    codes.append(X[c].astype("category").cat.codes.values)
for c in NUM_COLS:
    if X[c].nunique() <= P["nbins"]:
        codes.append(X[c].astype("category").cat.codes.values)
    else:
        q = np.unique(np.quantile(X[c], np.linspace(0, 1, P["nbins"] + 1)[1:-1]))
        codes.append(np.searchsorted(q, X[c].values))
C = np.stack(codes, 1).astype(np.int64)
card = C.max(0) + 1
num = X[NUM_COLS].astype(float).values
num = np.hstack([num, np.log1p(X[["amount_usd", "account_balance_usd"]].values)])
N = QuantileTransformer(n_quantiles=1000, output_distribution="normal").fit_transform(num).astype(np.float32)

Ctr, Cte, Ntr, Nte = C[is_tr], C[~is_tr], N[is_tr], N[~is_tr]
yv_all = y.values.astype(np.float32)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(int(k), P["emb"]) for k in card])
        d = len(card) * P["emb"] + N.shape[1]
        h = P["hidden"]
        self.mlp = nn.Sequential(
            nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(P["drop"]),
            nn.Linear(h, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(P["drop"]),
            nn.Linear(h, 1),
        )

    def forward(self, c, x):
        e = torch.cat([emb(c[:, i]) for i, emb in enumerate(self.embs)] + [x], 1)
        return self.mlp(e).squeeze(1)


def predict(model, c, x):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(c), 16384):
            out.append(torch.sigmoid(model(c[i:i + 16384], x[i:i + 16384])).cpu().numpy())
    return np.concatenate(out)


tc = lambda a: torch.tensor(a, device=dev)
Cte_t, Nte_t = tc(Cte), tc(Nte)
oof, test, t0 = np.zeros(len(y)), np.zeros(len(Cte)), time.time()
for k, (a, v) in enumerate(folds(y)[:P.get("nfolds", 5)]):
    ca, na, ya = tc(Ctr[a]), tc(Ntr[a]), tc(yv_all[a])
    cv, nv = tc(Ctr[v]), tc(Ntr[v])
    for s in range(P["seeds"]):
        torch.manual_seed(100 * k + s)
        model = Net().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=P["wd"])
        steps = P["epochs"] * (len(a) // P["bs"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, P["lr"], total_steps=steps)
        lossf = nn.BCEWithLogitsLoss()
        best, best_state = 0, None
        for ep in range(P["epochs"]):
            model.train()
            perm = torch.randperm(len(a), device=dev)
            for i in range(len(a) // P["bs"]):
                idx = perm[i * P["bs"]:(i + 1) * P["bs"]]
                opt.zero_grad()
                loss = lossf(model(ca[idx], na[idx]), ya[idx])
                loss.backward()
                opt.step()
                sched.step()
            pv = predict(model, cv, nv)
            auc = roc_auc_score(yv_all[v], pv)
            if P.get("verbose"): print(f"    ep {ep} auc={auc:.5f}", flush=True)
            if auc > best:
                best, best_state, best_pv = auc, {kk: vv.clone() for kk, vv in model.state_dict().items()}, pv
        model.load_state_dict(best_state)
        oof[v] += best_pv / P["seeds"]
        test += predict(model, Cte_t, Nte_t) / P["seeds"] / 5
    print(f"  fold {k}: auc={roc_auc_score(yv_all[v], oof[v]):.5f} t={time.time()-t0:.0f}s", flush=True)
save(name, oof, test, y)
