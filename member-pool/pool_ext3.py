"""Append (1) next2060 v3 members glmboost_cnt / glmboost_pair_cnt (test = their 3-seed full refit) and
(2) sametsssx own members, skipping 10-fold, pseudo-label / distillation (test labels from full-train models can
leak into OOF) and stacks. Folds checked against ours; OOF AUC checked against the manifest.
Downloaded files are read with allow_pickle=False. Back up the pool before running."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import ROOT, folds, load

P = ROOT / "pool"
_, y, _ = load()
yv = y.values
ours = np.zeros(len(yv), int)
for k, (a, v) in enumerate(folds(y)):
    ours[v] = k
info = json.load(open(P / "pool_names.json"))
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
newO, newT = [], []


def add(name, o, t):
    if name in info:
        print("skip (already in pool)", name)
        return
    info[name] = roc_auc_score(yv, o)
    newO.append(L(o))
    newT.append(L(t))
    print("added", name, round(info[name], 6))


# (1) next2060 v3
E = ROOT / "external" / "next2060_s6e11-next2060-oof_nov28"
oo, tt = pd.read_csv(E / "oof.csv"), pd.read_csv(E / "test.csv")
assert (oo.fold.values == ours).all() and (oo.is_fraud.values == yv).all() and len(tt) == 299984
for c in ["glmboost_cnt", "glmboost_pair_cnt"]:
    add("nx:" + c, oo[c].values.astype(float), tt[c + "_refit3"].values.astype(float))

# (2) sametsssx
E = ROOT / "external" / "sametsssx_s6e11-own-oof-members"
f = np.load(E / "folds.npy", allow_pickle=False)
print("sametsssx folds.npy", f.shape, f.dtype, "match ours:", np.array_equal(f, ours))
assert np.array_equal(f, ours), "sametsssx folds differ from ours"
M = pd.read_csv(E / "manifest.csv")
bad = ("10f_", "pl_", "pseudo", "distill", "stack", "caruana")
for _, r in M.iterrows():
    if any(b in r["name"] for b in bad):
        continue
    po, pt = E / f"oof_{r['name']}.npy", E / f"test_{r['name']}.npy"
    if not (po.exists() and pt.exists()):
        print("missing files", r["name"])
        continue
    o = np.load(po, allow_pickle=False).astype(float).ravel()
    t = np.load(pt, allow_pickle=False).astype(float).ravel()
    auc = roc_auc_score(yv, o)
    fa = [roc_auc_score(yv[ours == k], o[ours == k]) for k in range(5)]
    if abs(auc - r["oof_auc"]) > 2e-5 or t.shape != (299984,) or not np.isfinite(t).all():
        print("MISMATCH", r["name"], auc, r["oof_auc"], t.shape)
        continue
    add("ss:" + r["name"], o, t)

if newO:
    O = np.load(P / "pool_oof.npy")
    np.save(P / "pool_oof.npy", np.hstack([O, np.column_stack(newO).astype(np.float32)]))
    del O
    T = np.load(P / "pool_test.npy")
    np.save(P / "pool_test.npy", np.hstack([T, np.column_stack(newT).astype(np.float32)]))
    json.dump(info, open(P / "pool_names.json", "w"), indent=0)
print("pool size", len(info))
