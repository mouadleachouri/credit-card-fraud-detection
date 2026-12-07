"""GPU MLP on the k10 in-fold encodings (10 folds seed 777 + full refit), 4 seeds. Same recipe as train_mlp_te.py."""
import sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from common import BOOL_COLS, CAT_COLS, ROOT, folds, load
dev = "cuda"; SEEDS, EP, BS, LR, WD, H, DR, EMB = 4, 4, 1024, 1e-3, 1e-3, 128, .3, 4
DISC = CAT_COLS + ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes", "card_age_months", "customer_age"]
X, y, it = load(); X = X.drop(columns=["id"]); codes = np.column_stack([X[c].astype("category").cat.codes.values for c in DISC] + [X[c].values.astype(int) for c in BOOL_COLS]).astype(np.int64)
card = codes.max(0) + 1; Ctr, Cte = torch.tensor(codes[it], device=dev), torch.tensor(codes[~it], device=dev); yv = y.values.astype(np.float32); lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
class Net(nn.Module):
    def __init__(s, nf):
        super().__init__(); s.emb = nn.ModuleList([nn.Embedding(int(c), EMB) for c in card]); d = nf + EMB * len(card)
        s.mlp = nn.Sequential(nn.Linear(d, H), nn.SiLU(), nn.Dropout(DR), nn.Linear(H, H // 2), nn.SiLU(), nn.Dropout(DR), nn.Linear(H // 2, 1)); s.lin = nn.Linear(d, 1)
    def forward(s, x, c):
        z = torch.cat([x] + [e(c[:, i]) for i, e in enumerate(s.emb)], 1); return (s.mlp(z) + s.lin(z)).squeeze(1)
def pred(m, x, c):
    m.eval()
    with torch.no_grad(): return torch.cat([m(x[i:i + 65536], c[i:i + 65536]) for i in range(0, len(x), 65536)]).float().cpu().numpy()
oof, refit, fm, t0 = np.zeros(len(yv)), np.zeros(len(Cte)), np.zeros(len(Cte)), time.time()
for k, (a, v) in enumerate(folds(y)):
    E = {s: [] for s in "avt"}
    for d in ("cache_te", "cache_digit", "cache_digit2", "cache_cnt", "cache_pooled", "cache_joint"):
        z = np.load(ROOT / d / f"fold{k}.npz", allow_pickle=True); isc = np.array([str(c).startswith("cnt_") for c in z["cols"]])
        for s in "avt": E[s].append(np.where(isc, z[s], lg(z[s])).astype(np.float32))
    Ea, Ev, Et = (np.hstack(E[s]) for s in "avt"); sc = StandardScaler().fit(Ea)
    xa, xv, xt = (torch.tensor(np.clip(sc.transform(e), -6, 6), dtype=torch.float32, device=dev) for e in (Ea, Ev, Et)); del Ea, Ev, Et, E
    ya = torch.tensor(yv[a], device=dev); ca, cv = Ctr[torch.tensor(a, device=dev)], Ctr[torch.tensor(v, device=dev)]; pv, pt = 0, 0
    for s in range(SEEDS):
        torch.manual_seed(1000 * k + s); m = Net(xa.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); nb = (len(a) + BS - 1) // BS
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EP * nb, pct_start=.15); lf = nn.BCEWithLogitsLoss()
        for ep in range(EP):
            m.train(); p = torch.randperm(len(a), device=dev)
            for i in range(0, len(a), BS):
                b = p[i:i + BS]; opt.zero_grad(set_to_none=True); lf(m(xa[b], ca[b]), ya[b]).backward(); opt.step(); sch.step()
        pv, pt = pv + pred(m, xv, cv) / SEEDS, pt + pred(m, xt, Cte) / SEEDS
    if k < 10: oof[v] = pv; fm += pt / 10
    else: refit = pt
    print(f"fold {k}: {roc_auc_score(yv[v], pv):.5f} {time.time()-t0:.0f}s", flush=True); torch.cuda.empty_cache()
print("OOF", roc_auc_score(yv, oof)); np.savez(ROOT / "mlp_k10.npz", oof=oof, refit=refit, fm=fm)
