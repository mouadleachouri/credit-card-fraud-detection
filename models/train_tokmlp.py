"""Token MLP: every value as written in the CSV is split into GPT-2 BPE tokens; each (column, position, token)
slot gets a learned embedding (rare ones -> per-slot UNK), plus quantile-normalised numerics; MLP on top.
Discriminative cousin of the target-first LM. GPU. Usage: python train_tokmlp.py <name> [json_params]"""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from transformers import GPT2TokenizerFast

from common import DATA, NUM_COLS, folds, load, save

name = sys.argv[1]
P = dict(epochs=4, bs=1024, lr=1e-3, wd=1e-4, emb=8, hidden=512, drop=0.3, seeds=1, minc=30, maxtok=6,
         folds="0,1,2,3,4", emb_drop=0.1)
P.update(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
dev = "cuda"

_, y, is_tr = load()
yv = y.values.astype(np.float32)
raw = pd.concat([pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False),
                 pd.read_csv(DATA / "test.csv", dtype=str, keep_default_na=False)], ignore_index=True)
cols = [c for c in raw.columns if c not in ("id", "is_fraud")]
tok = GPT2TokenizerFast.from_pretrained("gpt2")
slots = []                                     # one integer array per (column, position)
for c in cols:
    u, inv = np.unique(raw[c].values, return_inverse=True)
    ids = [tok.encode(" " + v)[:P["maxtok"]] for v in u]
    L = max(len(t) for t in ids)
    M = np.full((len(u), L), -1, np.int64)
    for i, t in enumerate(ids):
        M[i, :len(t)] = t
    for p in range(L):
        slots.append(M[inv, p])
    if P.get("whole", 1):
        slots.append(inv.astype(np.int64))                                   # the full value string
        if "." in u[0] or any("." in x for x in u[:50]):
            slots.append(pd.factorize(raw[c].str.split(".").str[0])[0])      # integer part
            slots.append(pd.factorize(raw[c].str.split(".").str[1].fillna(""))[0])  # decimals
# per-slot vocab: tokens seen >= minc times over train+test (unsupervised), else UNK; -1 (padding) has its own id
codes = []
for s in slots:
    vals, cnt = np.unique(s, return_counts=True)
    keep = vals[(cnt >= P["minc"]) & (vals >= 0)]
    m = {v: i + 2 for i, v in enumerate(keep)}
    codes.append(np.array([m.get(v, 0 if v >= 0 else 1) for v in s], np.int64))
codes = np.column_stack(codes)
card = codes.max(0) + 1
print(f"{len(cols)} columns -> {codes.shape[1]} token slots, total vocab {card.sum()}", flush=True)
X, _, _ = load()
num = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10**6, random_state=0) \
    .fit_transform(X[NUM_COLS].values).astype(np.float32)
Ctr, Cte = torch.tensor(codes[is_tr]), torch.tensor(codes[~is_tr])
Ntr, Nte = torch.tensor(num[is_tr]), torch.tensor(num[~is_tr])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.off = torch.tensor(np.r_[0, np.cumsum(card)[:-1]], device=dev)
        self.emb = nn.Embedding(int(card.sum()), P["emb"])
        d = len(card) * P["emb"] + Ntr.shape[1]
        h = P["hidden"]
        self.ed = nn.Dropout(P["emb_drop"])
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Dropout(P["drop"]),
                                 nn.Linear(h, h // 2), nn.SiLU(), nn.Dropout(P["drop"]), nn.Linear(h // 2, 1))
        self.lin = nn.Linear(d, 1)

    def forward(self, c, x):
        z = torch.cat([self.ed(self.emb(c + self.off).flatten(1)), x], 1)
        return (self.mlp(z) + self.lin(z)).squeeze(1)


def predict(m, c, x):
    m.eval()
    with torch.no_grad():
        return torch.cat([m(c[i:i + 32768].to(dev), x[i:i + 32768].to(dev)).float().cpu()
                          for i in range(0, len(c), 32768)]).numpy()


oof, test = np.zeros(len(yv)), np.zeros(len(Cte))
fl = [int(f) for f in P["folds"].split(",")]
t0 = time.time()
for k, (a, v) in enumerate(folds(y)):
    if k not in fl:
        continue
    ca, xa, ya = Ctr[a].to(dev), Ntr[a].to(dev), torch.tensor(yv[a], device=dev)
    for s in range(P["seeds"]):
        torch.manual_seed(100 * k + s)
        m = Net().to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=P["lr"], weight_decay=P["wd"])
        nb = (len(a) + P["bs"] - 1) // P["bs"]
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=P["lr"], total_steps=P["epochs"] * nb, pct_start=0.15)
        lossf = nn.BCEWithLogitsLoss()
        for ep in range(P["epochs"]):
            m.train()
            perm = torch.randperm(len(a), device=dev)
            for i in range(0, len(a), P["bs"]):
                b = perm[i:i + P["bs"]]
                opt.zero_grad()
                lossf(m(ca[b], xa[b]), ya[b]).backward()
                opt.step()
                sch.step()
            pv = predict(m, Ctr[v], Ntr[v])
            print(f"  fold {k} seed {s} ep {ep + 1}: val {roc_auc_score(yv[v], pv):.5f} t={time.time() - t0:.0f}s", flush=True)
        oof[v] += pv / P["seeds"]
        test += predict(m, Cte, Nte) / P["seeds"] / len(fl)
    print(f"fold {k}: {roc_auc_score(yv[v], oof[v]):.5f}", flush=True)

if len(fl) == 5:
    sig = lambda z: 1 / (1 + np.exp(-z))
    save(name, sig(oof), sig(test), y)
