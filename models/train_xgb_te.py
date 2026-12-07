"""XGBoost (GPU) on raw features + cached leak-free TE features, seed-averaged.
Usage: python train_xgb_te.py <name> <optuna_rank|json_params> [n_seeds]"""

import json
import sys
import time

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from common import ROOT, cat_codes, folds, load, save

name, spec = sys.argv[1], sys.argv[2]
n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
if spec.isdigit():  # take the n-th best trial of the Optuna study
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.load_study(study_name=__import__("os").environ.get("STUDY", "xgb_raw_te"), storage=f"sqlite:///{ROOT}/optuna.db")
    best = sorted([t for t in st.trials if t.value], key=lambda t: -t.value)[int(spec)]
    params = best.params
    print("using trial", best.number, round(best.value, 6))
else:
    params = json.loads(spec)
p = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", **params)

X, y, is_tr = load()
X = X.drop(columns=["id"])
if "fe" in sys.argv[4:5]:
    from common import add_features
    X = add_features(X)
X = cat_codes(X)
Xtr, Xte = X[is_tr].reset_index(drop=True), X[~is_tr].reset_index(drop=True)
oof, test, t0 = np.zeros(len(Xtr)), np.zeros(len(Xte)), time.time()
for k, (a, v) in enumerate(folds(y)):
    z = np.load(ROOT / "cache_te" / f"fold{k}.npz", allow_pickle=True)
    Xa, Xv, Xt = Xtr.iloc[a].copy(), Xtr.iloc[v].copy(), Xte.copy()
    caches = [z] + [np.load(ROOT / f"cache_{d}" / f"fold{k}.npz", allow_pickle=True)
                    for d in ("digit", "digit2", "cnt") if d in sys.argv[4:]]
    for zz in caches:
        Xa = Xa.join(pd.DataFrame(zz["a"], columns=zz["cols"], index=Xa.index))
        Xv = Xv.join(pd.DataFrame(zz["v"], columns=zz["cols"], index=Xv.index))
        Xt = Xt.join(pd.DataFrame(zz["t"], columns=zz["cols"], index=Xt.index))
    da = xgb.DMatrix(Xa, y.iloc[a], enable_categorical=True)
    dv = xgb.DMatrix(Xv, y.iloc[v], enable_categorical=True)
    dt = xgb.DMatrix(Xt, enable_categorical=True)
    for s in range(n_seeds):
        m = xgb.train({**p, "seed": 1000 * k + s}, da, 20000, evals=[(dv, "v")],
                      early_stopping_rounds=300, verbose_eval=False)
        r = (0, m.best_iteration + 1)
        oof[v] += m.predict(dv, iteration_range=r) / n_seeds
        test += m.predict(dt, iteration_range=r) / n_seeds / 5
    print(f"  fold {k}: auc={roc_auc_score(y.iloc[v], oof[v]):.5f} t={time.time()-t0:.0f}s", flush=True)
save(name, oof, test, y)
