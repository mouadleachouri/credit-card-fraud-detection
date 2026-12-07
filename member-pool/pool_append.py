"""Append our own new models (preds/<name>_oof.npy / _test.npy) to the existing pool without rebuilding it.
Usage: python pool_append.py name1 name2 ..."""

import json
import sys

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import OUT, ROOT, load

P = ROOT / "pool"
_, y, _ = load()
info = json.load(open(P / "pool_names.json"))
O, T = np.load(P / "pool_oof.npy"), np.load(P / "pool_test.npy")
assert O.shape[1] == len(info) == T.shape[1]
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
newO, newT = [], []
for n in sys.argv[1:]:
    key = "me:" + n
    if key in info:
        print("already in pool:", key)
        continue
    o, t = np.load(OUT / f"{n}_oof.npy"), np.load(OUT / f"{n}_test.npy")
    info[key] = roc_auc_score(y, o)
    newO.append(L(o))
    newT.append(L(t))
    print(f"added {key} {info[key]:.5f}")
if newO:
    np.save(P / "pool_oof.npy", np.hstack([O, np.column_stack(newO).astype(np.float32)]))
    np.save(P / "pool_test.npy", np.hstack([T, np.column_stack(newT).astype(np.float32)]))
    json.dump(info, open(P / "pool_names.json", "w"), indent=0)
print("pool size:", len(info))
