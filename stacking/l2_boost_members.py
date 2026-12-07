"""Residual LightGBM on top of the stack, with pool members (not raw features) as inputs: captures member
interactions a linear stacker cannot. Outer seed-7 folds. Usage: python l2_boost_members.py <tag> <n_members>"""
import json, sys
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import ROOT, load
tag, nm = sys.argv[1], int(sys.argv[2])
P = ROOT / "pool"
_, y, _ = load(); yv = y.values
s = np.load(P / f"stack{tag}_oof.npy")
info = json.load(open(P / "pool_names.json")); names = list(info)
O = np.load(P / "pool_oof.npy", mmap_mode="r")
# best member of each source family, then the best overall, up to nm
order = sorted([i for i in range(len(names)) if names[i] != "am:sameer_glm10f"], key=lambda i: -info[names[i]])
fam, pick = set(), []
for i in order:
    f = names[i].split(":")[0] + ("_lm" if names[i].startswith("lm:") else "")
    if f not in fam or names[i].startswith("lm:"):
        fam.add(f); pick.append(i)
pick = pick[:nm]
print([names[i] for i in pick])
F = np.column_stack([np.asarray(O[:, i]) for i in pick] + [s])
p = dict(objective="binary", metric="auc", learning_rate=0.01, num_leaves=4, max_depth=2, min_child_samples=1000,
         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=10, seed=0)
oof = np.zeros(len(yv)); its = []
for a, v in StratifiedKFold(5, shuffle=True, random_state=7).split(F, yv):
    m = lgb.train(p, lgb.Dataset(F[a], yv[a], init_score=s[a]), 5000,
                  valid_sets=[lgb.Dataset(F[v], yv[v], init_score=s[v])], callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[v] = s[v] + m.predict(F[v], raw_score=True); its.append(m.best_iteration)
print(f"base {roc_auc_score(yv, s):.6f} boosted {roc_auc_score(yv, oof):.6f} its {its}")
