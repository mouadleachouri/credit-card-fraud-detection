"""Optuna search for XGBoost (GPU) with full 5-fold CV. Usage: python tune_xgb.py <raw|fe> <n_trials>"""

import sys

import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from common import ROOT, add_features, cat_codes, folds, load

fs, n_trials = sys.argv[1], int(sys.argv[2])
X, y, is_tr = load()
X = X.drop(columns=["id"])
if fs == "fe":
    X = add_features(X)
X = cat_codes(X)
Xtr = X[is_tr].reset_index(drop=True)
F = folds(y)
dms = []
for k, (a, v) in enumerate(F):
    Xa, Xv = Xtr.iloc[a].copy(), Xtr.iloc[v].copy()
    if "te" in sys.argv[3:4]:
        import pandas as pd
        for d in ["te"] + [d for d in ("digit", "digit2") if d in sys.argv[4:]]:
            z = np.load(ROOT / f"cache_{d}" / f"fold{k}.npz", allow_pickle=True)
            Xa = Xa.join(pd.DataFrame(z["a"], columns=z["cols"], index=Xa.index))
            Xv = Xv.join(pd.DataFrame(z["v"], columns=z["cols"], index=Xv.index))
    dms.append((xgb.DMatrix(Xa, y.iloc[a], enable_categorical=True),
                xgb.DMatrix(Xv, y.iloc[v], enable_categorical=True), v))
fs = fs + ("_te" if "te" in sys.argv[3:4] else "") + "".join("_" + d for d in sys.argv[4:])


def objective(trial):
    p = dict(
        objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda",
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 5),
        min_child_weight=trial.suggest_float("min_child_weight", 1, 200, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 1.0),
        colsample_bynode=trial.suggest_float("colsample_bynode", 0.3, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 100, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        gamma=trial.suggest_float("gamma", 1e-3, 5, log=True),
        max_bin=trial.suggest_categorical("max_bin", [128, 256, 512, 1024]),
        max_cat_to_onehot=trial.suggest_categorical("max_cat_to_onehot", [1, 16]),
        seed=0,
    )
    oof = np.zeros(len(Xtr))
    its = []
    for k, (da, dv, v) in enumerate(dms):
        m = xgb.train(p, da, 20000, evals=[(dv, "v")], early_stopping_rounds=300, verbose_eval=False)
        oof[v] = m.predict(dv, iteration_range=(0, m.best_iteration + 1))
        its.append(m.best_iteration)
        if k == 0:
            trial.report(roc_auc_score(y.iloc[v], oof[v]), 0)
            if trial.should_prune():
                raise optuna.TrialPruned()
    trial.set_user_attr("iters", its)
    return roc_auc_score(y, oof)


study = optuna.create_study(
    study_name=f"xgb_{fs}", direction="maximize", load_if_exists=True,
    storage=f"sqlite:///{ROOT}/optuna.db",
    pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
)
study.enqueue_trial(dict(learning_rate=0.03, max_depth=2, min_child_weight=5, subsample=0.8,
                         colsample_bytree=0.6, colsample_bynode=1.0, reg_lambda=5, reg_alpha=0.01,
                         gamma=0.01, max_bin=256, max_cat_to_onehot=16))
study.optimize(objective, n_trials=n_trials,
               callbacks=[lambda s, t: print(f"trial {t.number}: {t.value} best={s.best_value:.6f}", flush=True)])
print("BEST", study.best_value, study.best_params)
