"""GLM boost: logistic regression on logits of the (in-fold) target encodings + one-hot discretes,
then a shallow LightGBM that starts from the GLM logit (init_score) and learns corrections.
Saves both the GLM alone and the boosted model. Usage: python train_glmboost.py <name> [C]
Env TOL: lbfgs tolerance of the GLM (sklearn default 1e-4 stops early; 1e-7 converges)."""

import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse

from common import BOOL_COLS, CAT_COLS, ROOT, cat_codes, folds, load, save

name = sys.argv[1]
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
CACHES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["cache_te", "cache_digit"]
DISC = CAT_COLS + ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week",
                   "prior_disputes", "card_age_months", "customer_age"]

X, y, is_tr = load()
X = X.drop(columns=["id"])
Xtr, Xte = X[is_tr].reset_index(drop=True), X[~is_tr].reset_index(drop=True)
Xc = cat_codes(X)
Xctr, Xcte = Xc[is_tr].reset_index(drop=True), Xc[~is_tr].reset_index(drop=True)
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))

oof_g, oof_b = np.zeros(len(Xtr)), np.zeros(len(Xtr))
test_g, test_b = np.zeros(len(Xte)), np.zeros(len(Xte))
fm_g, fm_b = 0.0, 0.0
t0 = time.time()
for k, (a, v) in enumerate(folds(y)):
    E = {s: [] for s in "avt"}
    for d in CACHES:
        z = np.load(ROOT / d / f"fold{k}.npz", allow_pickle=True)
        for s in "avt":
            E[s].append(pd.DataFrame(z[s], columns=z["cols"]))
    Ea, Ev, Et = (pd.concat(E[s], axis=1) for s in "avt")
    # --- GLM
    oh = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(Xtr.iloc[a][DISC])
    # TE features (probabilities) enter as logits; count features (log1p counts) enter as they are
    iscnt = np.array([c.startswith("cnt_") for c in Ea.columns])
    tf = lambda Ep: np.where(iscnt, Ep.values, lg(Ep.values))
    sc = StandardScaler().fit(tf(Ea))
    mk = lambda Xp, Ep: sparse.hstack([oh.transform(Xp[DISC]), sparse.csr_matrix(sc.transform(tf(Ep))),
                                       sparse.csr_matrix(Xp[BOOL_COLS].values.astype(float))]).tocsr()
    Ma, Mv, Mt = mk(Xtr.iloc[a], Ea), mk(Xtr.iloc[v], Ev), mk(Xte, Et)
    glm = LogisticRegression(C=C, max_iter=20000, tol=float(os.environ.get("TOL", 1e-4))).fit(Ma, y.iloc[a])
    ga, gv, gt = glm.decision_function(Ma), glm.decision_function(Mv), glm.decision_function(Mt)
    if k < 10:
        oof_g[v] = gv
    
    # --- boost from the GLM logit ("glmonly_" features feed the GLM only)
    tree = [c for c in Ea.columns if not c.startswith("glmonly_")]
    Fa = pd.concat([Xctr.iloc[a].reset_index(drop=True), Ea[tree]], axis=1)
    Fv = pd.concat([Xctr.iloc[v].reset_index(drop=True), Ev[tree]], axis=1)
    Ft = pd.concat([Xcte, Et[tree]], axis=1)
    p = dict(objective="binary", learning_rate=0.02, max_depth=2, num_leaves=4,
             min_child_samples=200, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=10.0, max_cat_to_onehot=16, verbose=-1, n_jobs=11, seed=k)
    rounds = 1400 if k < 10 else 1540
    m = lgb.train(p, lgb.Dataset(Fa, y.iloc[a].values, init_score=ga), rounds)
    if k < 10:
        oof_b[v] = gv + m.predict(Fv, raw_score=True)
    tb = gt + m.predict(Ft, raw_score=True)
    if k == 10:
        test_g, test_b = gt, tb
    else:
        fm_g, fm_b = fm_g + gt / 10, fm_b + tb / 10
    print(f"  fold {k}: glm_iters={glm.n_iter_[0]} glm={roc_auc_score(y.iloc[v], gv):.5f} glmboost={roc_auc_score(y.iloc[v], oof_b[v]):.5f} "
          f"iters={rounds} t={time.time()-t0:.0f}s", flush=True)

np.savez(ROOT / f"{name}_fm.npz", fm_g=fm_g, fm_b=fm_b)
sig = lambda z: 1 / (1 + np.exp(-z))
save(name + "_glm", sig(oof_g), sig(test_g), y)
save(name, sig(oof_b), sig(test_b), y)
