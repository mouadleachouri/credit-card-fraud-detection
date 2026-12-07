"""LightGBM (shallow) + leak-free target-encoding features. Usage: python train_te.py <name> <specset> [json]"""

import json
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from common import add_features, cat_codes, folds, load, save
from te_features import te_block

name, specset = sys.argv[1], sys.argv[2]
extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}

HIGH = ["account_balance_usd", "amount_usd", "hours_since_last_txn", "distance_from_home_km",
        "merchant_risk_score", "velocity_score"]
SPECS = {
    "single": [(c,) for c in HIGH],
    "pairs": [(c,) for c in HIGH] + [
        ("account_balance_usd", "customer_age"), ("account_balance_usd", "card_type"),
        ("amount_usd", "merchant_category"), ("account_balance_usd", "card_age_months"),
        ("customer_age", "card_age_months"), ("merchant_category", "auth_method"),
        ("auth_method", "channel"), ("merchant_category", "device_type"),
    ],
}[specset]

X, y, is_tr = load()
X = X.drop(columns=["id"])
use_fe = extra.pop("fe", False)
if use_fe:
    X = add_features(X)
X = cat_codes(X)
Xtr, Xte = X[is_tr].reset_index(drop=True), X[~is_tr].reset_index(drop=True)

p = dict(objective="binary", metric="auc", learning_rate=0.05, max_depth=2, num_leaves=4,
         min_child_samples=100, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
         lambda_l2=5.0, max_cat_to_onehot=16, verbose=-1, n_jobs=-1)
p.update(extra)
oof, test, t0 = np.zeros(len(Xtr)), np.zeros(len(Xte)), time.time()
for k, (a, v) in enumerate(folds(y)):
    Xa, Xv = Xtr.iloc[a], Xtr.iloc[v]
    Fa, Fv, Ft = te_block(Xa, y.iloc[a], Xv, Xte, SPECS, seed=k)
    Xa, Xv, Xt = Xa.join(Fa), Xv.join(Fv), Xte.join(Ft)
    m = lgb.train({**p, "seed": k}, lgb.Dataset(Xa, y.iloc[a]), 20000,
                  valid_sets=[lgb.Dataset(Xv, y.iloc[v])],
                  callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[v] = m.predict(Xv)
    test += m.predict(Xt) / 5
    print(f"  fold {k}: auc={roc_auc_score(y.iloc[v], oof[v]):.5f} iters={m.best_iteration} t={time.time()-t0:.0f}s", flush=True)
save(name, oof, test, y)
