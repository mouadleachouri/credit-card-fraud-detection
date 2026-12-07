"""Append new public banks (verified same SKF42 folds) to the pool. Usage: python pool_ext.py [--dry]"""
import json, sys
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load

E, P = ROOT / "external", ROOT / "pool"
_, y, _ = load(); yv = y.values
ours = np.zeros(len(yv), int)
for k, (a, v) in enumerate(folds(y)):
    ours[v] = k
new = {}

def add(name, o, t):
    o, t = np.asarray(o, float).ravel(), np.asarray(t, float).ravel()
    assert o.shape == (len(yv),) and t.shape == (299984,) and not (np.isnan(o).any() or np.isnan(t).any()), name
    new[name] = (o, t, roc_auc_score(yv, o))

for tag, d in [("bz", "bizziberri_s6e11-digit-te-shallow-trees-oof"), ("nx", "next2060_s6e11-next2060-oof")]:
    O, T = pd.read_csv(E / d / "oof.csv"), pd.read_csv(E / d / "test.csv")
    assert (O.is_fraud.values == yv).all()
    ok = (pd.crosstab(O.fold.values, ours).values.max(1) == np.bincount(ours)).all()
    print(d, "folds", "OK" if ok else "MISMATCH")
    if ok:
        for c in O.columns[3:]:
            tc = c + "_refit3" if c + "_refit3" in T else c   # prefer refit test preds when available
            add(f"{tag}:{c}", O[c], T[tc])
d = E / "dimitriostsiakoulias_s6e11-fraud-stack-oof-test-predictions"
M = pd.read_csv(d / "members.csv")
for _, r in M.iterrows():
    o = np.load(d / f"oof_{r.model_id}.npy", allow_pickle=False)
    fa = [roc_auc_score(yv[ours == k], o[ours == k]) for k in range(5)]
    ok = max(abs(fa[k] - r[f"fold{k}_auc"]) for k in range(5)) < 2e-5
    if not ok:
        print("  fold mismatch", r.model_id, np.round(fa, 6), r[[f"fold{k}_auc" for k in range(5)]].values)
        continue
    add("dt:" + r.model_id, o, np.load(d / f"test_{r.model_id}.npy", allow_pickle=False))
for n, (o, t, a) in sorted(new.items(), key=lambda kv: -kv[1][2]):
    print(f"  {n:40s} {a:.6f}")
if "--dry" not in sys.argv:
    info = json.load(open(P / "pool_names.json"))
    L = lambda v: logit((rankdata(v) - 0.5) / len(v))
    keys = [n for n in new if n not in info]
    O = np.load(P / "pool_oof.npy"); O = np.hstack([O, np.column_stack([L(new[n][0]) for n in keys]).astype(np.float32)])
    np.save(P / "pool_oof.npy", O); del O
    T = np.load(P / "pool_test.npy"); T = np.hstack([T, np.column_stack([L(new[n][1]) for n in keys]).astype(np.float32)])
    np.save(P / "pool_test.npy", T)
    for n in keys:
        info[n] = new[n][2]
    json.dump(info, open(P / "pool_names.json", "w"), indent=0)
    print("added", len(keys), "pool size", len(info))
