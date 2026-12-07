"""XGBoost depth 2 and depth 3 (GPU) on the k10 encodings + raw columns; 10 folds (seed 777) + full refit, fixed rounds."""
import sys, time
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
from common import CAT_COLS, ROOT, folds, load
X, y, it = load(); X = X.drop(columns=["id"]).copy(); yv = y.values
for c in CAT_COLS: X[c] = pd.factorize(X[c])[0]
R = X.values.astype(np.float32); Rtr, Rte = R[it], R[~it]; lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
CFG = {"d2": (dict(max_depth=2, eta=.05, min_child_weight=20, subsample=.8, colsample_bytree=.4, reg_lambda=20), 1700), "d3": (dict(max_depth=3, eta=.03, min_child_weight=40, subsample=.8, colsample_bytree=.25, reg_lambda=40), 1100)}
O = {k: np.zeros(len(yv)) for k in CFG}; T = {}; t0 = time.time()
for k, (a, v) in enumerate(folds(y)):
    E = {s: [] for s in "avt"}
    for d in ("cache_te", "cache_digit", "cache_digit2", "cache_cnt", "cache_pooled"):
        z = np.load(ROOT / d / f"fold{k}.npz", allow_pickle=True); isc = np.array([str(c).startswith("cnt_") for c in z["cols"]])
        for s in "avt": E[s].append(np.where(isc, z[s], lg(z[s])).astype(np.float32))
    Fa, Fv, Ft = np.hstack([Rtr[a]] + E["a"]), np.hstack([Rtr[v]] + E["v"]), np.hstack([Rte] + E["t"]); del E
    da = xgb.QuantileDMatrix(Fa, yv[a], max_bin=512); del Fa; dv, dt = xgb.DMatrix(Fv), xgb.DMatrix(Ft); msg = []
    for n, (p, r) in CFG.items():
        m = xgb.train(dict(p, objective="binary:logistic", tree_method="hist", device="cuda", max_bin=512, seed=k), da, int(r * (1.1 if k == 10 else 1)))
        if k < 10: O[n][v] = m.predict(dv, output_margin=True); msg.append(round(roc_auc_score(yv[v], O[n][v]), 5))
        else: T[n] = m.predict(dt, output_margin=True)
    print(f"fold {k} {msg} {time.time()-t0:.0f}s", flush=True)
for n in CFG: print(n, "OOF", roc_auc_score(yv, O[n])); np.savez(ROOT / f"xgb{n}_k10.npz", oof=O[n], refit=T[n])
