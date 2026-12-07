"""High-variance learner stand-in for an LM: 5-fold mean (80% data each) vs the mean of m refits (100% data, other seeds), on unseen H."""
import time
import lightgbm as lgb
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import cat_codes, folds, load
import fl_d
from fl_d import delong
X, y, it = load(); yv = y.values; fl_d.yv = yv
Xc = cat_codes(X.drop(columns=["id"]))[it].reset_index(drop=True)
PAR = dict(objective="binary", learning_rate=.08, max_depth=3, num_leaves=8, min_child_samples=200, feature_fraction=.6, bagging_fraction=.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=11)
def fit(a, seed, R=350): return lgb.train(dict(PAR, seed=seed, feature_fraction_seed=seed, bagging_seed=seed), lgb.Dataset(Xc.iloc[a], yv[a]), R)
t0 = time.time(); S = {}
def put(n, H, s): S.setdefault(n, np.zeros(len(yv)))[H] = s
for k, (I, H) in enumerate(folds(y)):
    fm, rf = [], []
    for a, v in StratifiedKFold(5, shuffle=True, random_state=42).split(I, yv[I]): fm.append(fit(I[a], 1).predict(Xc.iloc[H], raw_score=True))
    for s in range(5): rf.append(fit(I, 100 + s).predict(Xc.iloc[H], raw_score=True))
    f5 = [fit(I, 200 + s, 437).predict(Xc.iloc[H], raw_score=True) for s in range(3)]       # 1.25x rounds, the size of the data gain
    put("fold mean (5 models, 80%)", H, np.mean(fm, 0)); put("1 refit", H, rf[0]); put("mean of 3 refits", H, np.mean(rf[:3], 0)); put("mean of 5 refits", H, np.mean(rf, 0))
    put("mean of 3 refits, 1.25x rounds", H, np.mean(f5, 0)); put("fold mean + 5 refits (avg)", H, np.mean(fm, 0) + np.mean(rf, 0))
    print(f"outer {k} {time.time()-t0:.0f}s", {n: round(roc_auc_score(yv[H], s[H]), 5) for n, s in S.items()}, flush=True)
b = "fold mean (5 models, 80%)"
print(); [print("%-34s AUC %.6f  vs fold mean %+.6f z=%.2f" % ((n, np.mean([roc_auc_score(yv[H], s[H]) for _, H in folds(y)])) + (delong(S[b], s) if n != b else (0, 0)))) for n, s in S.items()]
