"""Does the CV gain from a 10-fold member (other seed, refit on test) survive on unseen rows? One outer fold H plays the
test set. Matched members: 5-fold OOF + mean of the 5 models on H. Extra member V: the same recipe, 10 folds (seed 2026),
refit on all inner rows for H. Compare the apparent (nested CV) and the true (H) gain of adding V, over 5 outer folds."""
import sys, time
import lightgbm as lgb
import numpy as np, torch
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import BOOL_COLS, CAT_COLS, NUM_COLS, cat_codes, folds, load
from fastlab import newton
from fl_d import delong
import fl_d, glmm
from common import ROOT
dev = "cuda"
X, y, it = load(); yv = y.values; Y = torch.tensor(yv, device=dev, dtype=torch.float32)
Xc = cat_codes(X.drop(columns=["id"]))[it].reset_index(drop=True)
CODES, SIZES, NAMES = glmm.load_codes("P25,P8")
CB, SB, _ = glmm.load_codes("P25")
ca = dict(glmm.cfg, sweeps=80, kappa=0.8, drop="P25,P8"); cb = dict(glmm.cfg, sweeps=80, kappa=0.85)
gz = lambda a, C, S, cf: glmm.fit(C, S, Y, torch.tensor(a, device=dev), None, cf, None)[0].cpu().numpy()
def lgbm(a):
    m = lgb.train(dict(objective="binary", learning_rate=.08, max_depth=3, num_leaves=8, min_child_samples=200, feature_fraction=.6, bagging_fraction=.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=10, seed=1), lgb.Dataset(Xc.iloc[a], yv[a]), 350)
    return lambda r: m.predict(Xc.iloc[r], raw_score=True)
lo = lambda o: logit((rankdata(o) - .5) / len(o))
t0 = time.time(); ALL = {k: np.full(len(yv), np.nan) for k in ("A", "B", "Bhalf")}; rows = []
for k, (I, H) in enumerate(folds(y)):
    yi = yv[I]; m5 = list(StratifiedKFold(5, shuffle=True, random_state=42).split(I, yi)); m10 = list(StratifiedKFold(10, shuffle=True, random_state=2026).split(I, yi))
    O, T = {}, {}
    for nm, C, S, cf in (("glmm_a", CODES, SIZES, ca), ("glmm_b", CB, SB, cb)):
        o, h = np.zeros(len(I)), np.zeros(len(H))
        for a, v in m5: z = gz(I[a], C, S, cf); o[v] = z[I[v]]; h += z[H] / 5
        O[nm], T[nm] = o, h
    o, h = np.zeros(len(I)), np.zeros(len(H))
    for a, v in m5: f = lgbm(I[a]); o[v] = f(I[v]); h += f(H) / 5
    O["lgb"], T["lgb"] = o, h
    o = np.zeros(len(I))
    for a, v in m10: z = gz(I[a], CODES, SIZES, ca); o[v] = z[I[v]]
    O["V"], T["V"] = o, gz(I, CODES, SIZES, ca)[H]
    T["a_refit"] = T["V"]; T["b_refit"] = gz(I, CB, SB, cb)[H]; f = lgbm(I); T["lgb_refit"] = f(H)
    h = np.zeros(len(H))
    for a, v in m10: h += gz(I[a], CODES, SIZES, ca)[H] / 10
    T["V_fmean"] = h
    np.savez(ROOT / f"preds/mini_{k}.npz", I=I, H=H, **{"O_" + n: q for n, q in O.items()}, **{"T_" + n: q for n, q in T.items()})
    print(f"outer {k} {time.time()-t0:.0f}s on H: " + str({n: round(roc_auc_score(yv[H], T[n]), 5) for n in T}), flush=True)
