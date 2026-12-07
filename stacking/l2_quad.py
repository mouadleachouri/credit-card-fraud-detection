"""Logistic stack + squared terms of the top-|weight| members (lets the stacker bend each member's curve)."""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import ROOT, load
P = ROOT / "pool"
_, y, _ = load(); yv = y.values
info = json.load(open(P / "pool_names.json")); names = list(info)
ex = ("am:sameer_glm10f", "me:mlpte_s3", "dh:")
keep = [i for i, n in enumerate(names) if not n.startswith(ex)]
best = max(info[names[i]] for i in keep)
keep = sorted([i for i in keep if info[names[i]] >= best - 0.008], key=lambda i: -info[names[i]])
O = np.load(P / "pool_oof.npy", mmap_mode="r")
X = np.asarray(O[:, keep]); C = np.corrcoef(X.T); sel = []
for a in range(len(keep)):
    if all(C[a, b] < 0.99995 for b in sel): sel.append(a)
X = X[:, sel]; X = (X - X.mean(0)) / X.std(0)
w = LogisticRegression(C=0.01, max_iter=3000).fit(X, yv).coef_[0]   # only used to rank members (unsupervised wrt the outer folds? no: see note)
order = np.argsort(-np.abs(w))
for K in [int(k) for k in sys.argv[1].split(",")]:
    Q = X[:, order[:K]] ** 2
    Q = (Q - Q.mean(0)) / Q.std(0)
    Z = np.hstack([X, Q]) if K else X
    res = []
    for s in [7, 8, 9]:
        oof = np.zeros(len(yv))
        for a, v in StratifiedKFold(5, shuffle=True, random_state=s).split(Z, yv):
            oof[v] = LogisticRegression(C=0.01, max_iter=3000).fit(Z[a], yv[a]).decision_function(Z[v])
        res.append(roc_auc_score(yv, oof))
    print(f"K={K}: {np.mean(res):.6f} {np.round(res, 6).tolist()}", flush=True)
