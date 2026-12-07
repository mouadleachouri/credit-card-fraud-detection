"""Residual scan: does the v8 nested stack OOF still mis-predict fraud counts in any slice of the raw data?
For every key: chi2 = sum (O-E)^2/Var over cells with Var>=3, expressed as z vs its df (null ~ N(0,1))."""
import itertools

import numpy as np
import pandas as pd

from common import BOOL_COLS, CAT_COLS, DATA, NUM_COLS, ROOT, load

X, y, is_tr = load()
yv = y.values
s = np.load(ROOT / "pool/stackg_v8_oof.npy")
p = 1 / (1 + np.exp(-s))
p = p * yv.mean() / p.mean()
var = p * (1 - p)
Xt = X[is_tr].reset_index(drop=True)
raw = pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False)
print("calibration by decile of score (obs, exp):")
q = pd.qcut(p, 10, labels=False)
print([(int(yv[q == k].sum()), round(p[q == k].sum(), 1)) for k in range(10)])


def z(code):
    n = code.max() + 1
    O, E, V = (np.bincount(code, weights=w, minlength=n) for w in (yv, p, var))
    ok = V >= 3
    c = ((O - E)[ok] ** 2 / V[ok]).sum()
    df = ok.sum()
    return (c - df) / np.sqrt(2 * df) if df > 1 else 0.0, df


keys = {}
f = lambda v: pd.factorize(v)[0]
for c in NUM_COLS + CAT_COLS + BOOL_COLS:
    keys[c + "|exact"] = f(raw[c])
    if c in NUM_COLS:
        keys[c + "|q50"] = f(pd.qcut(Xt[c], 50, duplicates="drop", labels=False))
        r = raw[c]
        keys[c + "|last"] = f(r.str[-1])
        keys[c + "|last2"] = f(r.str[-2:])
        keys[c + "|first"] = f(r.str[0])
        keys[c + "|first2"] = f(r.str[:2])
        keys[c + "|len"] = f(r.str.len())
        keys[c + "|dec"] = f(r.str.split(".").str[1].fillna("none"))
ids = raw["id"].astype(int).values
for m in (2, 3, 5, 7, 8, 10, 16, 32, 64, 100, 128, 256, 1000):
    keys[f"id%{m}"] = ids % m
keys["id//2000"] = ids // 2000
keys["rowlen"] = f(raw[NUM_COLS].apply(lambda c: c.str.len()).sum(axis=1))
for a, b in [("amount_usd", "account_balance_usd"), ("distance_from_home_km", "hours_since_last_txn"),
             ("amount_usd", "velocity_score"), ("amount_usd", "txn_count_last_24h"), ("card_age_months", "customer_age")]:
    keys[f"{a}/{b}"] = f(pd.qcut(Xt[a] / (Xt[b].abs() + 1), 100, duplicates="drop", labels=False))
single = sorted(((z(v)[0], z(v)[1], k) for k, v in keys.items()), reverse=True)
print(f"{len(single)} single keys; z mean {np.mean([t[0] for t in single]):.2f} sd {np.std([t[0] for t in single]):.2f}; top:")
for t in single[:12]:
    print("  z=%.2f df=%d %s" % t)
B = {}
for c in NUM_COLS:
    B[c] = f(pd.qcut(Xt[c], 12, duplicates="drop", labels=False))
    if Xt[c].nunique() > 50:
        B[c + "|last"] = f(raw[c].str[-1])
for c in CAT_COLS + BOOL_COLS:
    B[c] = f(raw[c])
pairs = []
for a, b in itertools.combinations(B, 2):
    if a.split("|")[0] != b.split("|")[0]:
        zz, df = z(B[a] * (B[b].max() + 1) + B[b])
        pairs.append((zz, df, a + " x " + b))
pairs.sort(reverse=True)
print(f"{len(pairs)} pairs; z mean {np.mean([t[0] for t in pairs]):.2f} sd {np.std([t[0] for t in pairs]):.2f}; top:")
for t in pairs[:12]:
    print("  z=%.2f df=%d %s" % t)
# null reference: same keys, labels redrawn from p
rng = np.random.default_rng(0)
yreal, nul = yv, []
for _ in range(3):
    yv = (rng.random(len(p)) < p).astype(int)
    nul += [z(v)[0] for v in keys.values()]
print(f"null (labels redrawn from p), single keys: mean {np.mean(nul):.2f} sd {np.std(nul):.2f} max {np.max(nul):.2f}")
from sklearn.metrics import roc_auc_score
sim = [roc_auc_score(rng.random(len(p)) < p, p) for _ in range(10)]
print(f"AUC if p were the exact truth: {np.mean(sim):.5f} +- {np.std(sim):.5f}; actual {roc_auc_score(yreal, p):.5f}")
