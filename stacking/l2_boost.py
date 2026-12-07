"""Residual boosting on the stack: shallow LightGBM with init_score = honest stack OOF logit,
features = raw columns. Outer folds = seed 7 (same as the stack OOF). Usage: python l2_boost.py <tag> [lr] [leaves] [mcs]"""
import sys
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import ROOT, cat_codes, load

tag = sys.argv[1]
lr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
nl = int(sys.argv[3]) if len(sys.argv) > 3 else 4
mcs = int(sys.argv[4]) if len(sys.argv) > 4 else 500
P = ROOT / "pool"
X, y, is_tr = load()
Xc = cat_codes(X.drop(columns=["id"]))
F, FT = Xc[is_tr].reset_index(drop=True), Xc[~is_tr].reset_index(drop=True)
s, st = np.load(P / f"stack{tag}_oof.npy"), np.load(P / f"stack{tag}_test.npy")
yv = y.values
print("base", roc_auc_score(yv, s))
p = dict(objective="binary", metric="auc", learning_rate=lr, num_leaves=nl, max_depth=-1 if nl > 4 else 2,
         min_child_samples=mcs, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0,
         max_cat_to_onehot=16, verbose=-1, n_jobs=8, seed=0)
oof = np.zeros(len(yv)); its = []
for a, v in StratifiedKFold(5, shuffle=True, random_state=7).split(F, yv):
    m = lgb.train(p, lgb.Dataset(F.iloc[a], yv[a], init_score=s[a]), 5000,
                  valid_sets=[lgb.Dataset(F.iloc[v], yv[v], init_score=s[v])],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[v] = s[v] + m.predict(F.iloc[v], raw_score=True); its.append(m.best_iteration)
    print(f"  fold: base {roc_auc_score(yv[v], s[v]):.6f} boost {roc_auc_score(yv[v], oof[v]):.6f} it {m.best_iteration}", flush=True)
print(f"base {roc_auc_score(yv, s):.6f} boosted {roc_auc_score(yv, oof):.6f} its {its}")
