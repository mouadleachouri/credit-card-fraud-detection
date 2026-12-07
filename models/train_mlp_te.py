"""MLP on the cached in-fold target encodings (same inputs as the GLM boost) + embeddings of the discrete
columns, with a linear skip path (GLM inside the net). CPU friendly.
Usage: python train_mlp_te.py <name> [json_params]"""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import BOOL_COLS, CAT_COLS, ROOT, folds, load, save

name = sys.argv[1]
P = dict(epochs=6, bs=1024, lr=1e-3, wd=1e-4, hidden=512, drop=0.2, emb=4, seeds=1, threads=8,
         caches="cache_te,cache_digit,cache_digit2,cache_cnt,cache_pooled,cache_joint", folds="0,1,2,3,4")
P.update(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
torch.set_num_threads(P["threads"])
DISC = CAT_COLS + ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week",
                   "prior_disputes", "card_age_months", "customer_age"]

X, y, is_tr = load()
X = X.drop(columns=["id"])
codes = np.column_stack([X[c].astype("category").cat.codes.values for c in DISC] +
                        [X[c].values.astype(int) for c in BOOL_COLS]).astype(np.int64)
card = codes.max(0) + 1
Ctr, Cte = codes[is_tr], codes[~is_tr]
yv = y.values.astype(np.float32)
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))


class Net(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(int(c), P["emb"]) for c in card])
        d = nf + P["emb"] * len(card)
        h = P["hidden"]
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Dropout(P["drop"]),
                                 nn.Linear(h, h // 2), nn.SiLU(), nn.Dropout(P["drop"]), nn.Linear(h // 2, 1))
        self.lin = nn.Linear(d, 1)

    def forward(self, x, c):
        z = torch.cat([x] + [e(c[:, i]) for i, e in enumerate(self.emb)], 1)
        return (self.mlp(z) + self.lin(z)).squeeze(1)


def predict(m, x, c):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 16384):
            out.append(m(x[i:i + 16384], c[i:i + 16384]).numpy())
    return np.concatenate(out)


oof, test = np.zeros(len(yv)), np.zeros(len(Cte))
fl = [int(f) for f in P["folds"].split(",")]
t0 = time.time()
for k, (a, v) in enumerate(folds(y)):
    if k not in fl:
        continue
    E = {s: [] for s in "avt"}
    for d in P["caches"].split(","):
        z = np.load(ROOT / d / f"fold{k}.npz", allow_pickle=True)
        for s in "avt":
            E[s].append(pd.DataFrame(z[s], columns=z["cols"]))
    Ea, Ev, Et = (pd.concat(E[s], axis=1) for s in "avt")
    iscnt = np.array([c.startswith("cnt_") for c in Ea.columns])
    tf = lambda Ep: np.where(iscnt, Ep.values, lg(Ep.values))
    sc = StandardScaler().fit(tf(Ea))
    xa, xv, xt = (torch.tensor(np.clip(sc.transform(tf(e)), -6, 6), dtype=torch.float32) for e in (Ea, Ev, Et))
    ca, cv, ct = torch.tensor(Ctr[a]), torch.tensor(Ctr[v]), torch.tensor(Cte)
    ya = torch.tensor(yv[a])
    for s in range(P["seeds"]):
        torch.manual_seed(100 * k + s)
        m = Net(xa.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=P["lr"], weight_decay=P["wd"])
        steps = P["epochs"] * ((len(a) + P["bs"] - 1) // P["bs"])
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=P["lr"], total_steps=steps, pct_start=0.15)
        lossf = nn.BCEWithLogitsLoss()
        for ep in range(P["epochs"]):
            m.train()
            perm = torch.randperm(len(a))
            for i in range(0, len(a), P["bs"]):
                b = perm[i:i + P["bs"]]
                opt.zero_grad()
                lossf(m(xa[b], ca[b]), ya[b]).backward()
                opt.step()
                sch.step()
            pv = predict(m, xv, cv)
            print(f"  fold {k} seed {s} ep {ep + 1}: val {roc_auc_score(yv[v], pv):.5f} t={time.time() - t0:.0f}s", flush=True)
        oof[v] += pv / P["seeds"]
        test += predict(m, xt, ct) / P["seeds"] / len(fl)
    print(f"fold {k}: {roc_auc_score(yv[v], oof[v]):.5f}", flush=True)

if len(fl) == 5:
    sig = lambda z: 1 / (1 + np.exp(-z))
    save(name, sig(oof), sig(test), y)
