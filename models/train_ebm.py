"""Explainable Boosting Machine (GA2M: per-feature shape functions + pairwise interactions).
Usage: python train_ebm.py <name> [json_params]"""

import json
import sys
import time

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

from common import folds, load, save

name = sys.argv[1]
P = dict(interactions=15, max_bins=512, outer_bags=8, learning_rate=0.02,
         min_samples_leaf=50, n_jobs=-1, random_state=0)
P.update(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
nf = P.pop("nfolds", 5)

X, y, is_tr = load()
X = X.drop(columns=["id"])
Xtr, Xte = X[is_tr].reset_index(drop=True), X[~is_tr].reset_index(drop=True)
oof, test, t0 = np.zeros(len(Xtr)), np.zeros(len(Xte)), time.time()
use_te = P.pop("te", False)
for k, (a, v) in enumerate(folds(y)[:nf]):
    Xa, Xv, Xt = Xtr.iloc[a].copy(), Xtr.iloc[v].copy(), Xte.copy()
    if use_te:
        from common import ROOT

        import pandas as pd
        dirs = {"digit": ["cache_te", "cache_digit"], "digit2": ["cache_te", "cache_digit", "cache_digit2"]}.get(use_te, ["cache_te"])
        for d in dirs:
            z = np.load(ROOT / d / f"fold{k}.npz", allow_pickle=True)
            Xa = Xa.join(pd.DataFrame(z["a"], columns=z["cols"], index=Xa.index))
            Xv = Xv.join(pd.DataFrame(z["v"], columns=z["cols"], index=Xv.index))
            Xt = Xt.join(pd.DataFrame(z["t"], columns=z["cols"], index=Xt.index))
    m = ExplainableBoostingClassifier(**P)
    m.fit(Xa, y.iloc[a])
    oof[v] = m.predict_proba(Xv)[:, 1]
    test += m.predict_proba(Xt)[:, 1] / 5
    print(f"  fold {k}: auc={roc_auc_score(y.iloc[v], oof[v]):.5f} t={time.time()-t0:.0f}s", flush=True)
    if k == 0:
        terms = [n for n in m.term_names_ if " & " in n]
        print("  pairs:", terms, flush=True)
if nf == 5:
    save(name, oof, test, y)
