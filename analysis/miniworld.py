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
    Zo = {n: lo(q) for n, q in O.items()}; Zt = {n: lo(q) for n, q in T.items()}
    res = {}
    for nm, ks in (("A", ["glmm_a", "glmm_b", "lgb"]), ("B", ["glmm_a", "glmm_b", "lgb", "V"])):
        M = np.column_stack([Zo[q] for q in ks]); mu, sd = M.mean(0), M.std(0); G = torch.tensor((M - mu) / sd, device=dev, dtype=torch.float32); Gt = torch.tensor((np.column_stack([Zt[q] for q in ks]) - mu) / sd, device=dev, dtype=torch.float32); yt = torch.tensor(yi, device=dev, dtype=torch.float32)
        cv = np.zeros(len(I))
        for a, v in StratifiedKFold(5, shuffle=True, random_state=7).split(I, yi):
            at = torch.tensor(a, device=dev); b = newton(G[at], yt[at], .02); cv[v] = (G[torch.tensor(v, device=dev)] @ b[:-1].float()).cpu().numpy()
        b = newton(G, yt, .02); s = (Gt @ b[:-1].float()).cpu().numpy(); ALL[nm][H] = rankdata(s)
        res[nm] = (roc_auc_score(yi, cv), roc_auc_score(yv[H], s), b[:-1].cpu().numpy().round(2).tolist())
    rows.append((res["B"][0] - res["A"][0], res["B"][1] - res["A"][1]))
    print(f"outer {k} ({time.time()-t0:.0f}s): CV {res['A'][0]:.5f} -> {res['B'][0]:.5f} ({rows[-1][0]:+.6f}) | unseen H {res['A'][1]:.5f} -> {res['B'][1]:.5f} ({rows[-1][1]:+.6f}) | weights A {res['A'][2]} B {res['B'][2]} | singles on H " + str({n: round(roc_auc_score(yv[H], T[n]), 5) for n in T}) + " OOF " + str({n: round(roc_auc_score(yi, O[n]), 5) for n in O}), flush=True)
R = np.array(rows); print("mean apparent CV gain %+.6f | mean true gain on unseen rows %+.6f" % tuple(R.mean(0)))
fl_d.yv = yv; d = delong(ALL["A"], ALL["B"]); print("pooled unseen-row gain %+.6f z=%.2f" % d)
