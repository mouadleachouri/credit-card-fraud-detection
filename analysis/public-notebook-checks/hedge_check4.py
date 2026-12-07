"""(a) Better copy of the public file on the top rows (all members + raw columns), tested on the labels. (b) Every chain step, its
score-free part only (residual after a fine binning on our own score), added to our ranking: AUC change on the labels."""
import sys
sys.path.insert(0, sys.argv[1])
import lightgbm as lgb
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from common import CAT_COLS, ROOT, load
from fastlab import members, yv
import fl_d
fl_d.yv = yv
D = ROOT / "external/k_areebbb_small-rank-shift_nov29"
rl = lambda v: logit((rankdata(v) - .5) / len(v))
Xn, names, auc, Xt = members(test=True)
s8o, s8t = np.load(ROOT / "pool/stackg_v8_oof.npy"), np.load(ROOT / "pool/stackg_v8_test.npy")
X, y, it = load(); R = X.drop(columns=["id"]).copy()
for c in CAT_COLS: R[c] = pd.factorize(R[c])[0]
Rn, Rt = R[it].values.astype(np.float32), R[~it].values.astype(np.float32)
S = rl(pd.read_csv(D / "submission.csv").is_fraud.values); O = rl(s8t); oo = rl(s8o)
topn, topt = np.flatnonzero(oo > np.quantile(oo, .7)), np.flatnonzero(O > np.quantile(O, .7))
Ft, Fn = np.column_stack([O, Xt, Rt])[topt], np.column_stack([oo, Xn, Rn])[topn]
D_ = (S - O)[topt]; print(f"(a) copy of (theirs - ours) on the top 30% rows, {Ft.shape[1]} inputs", flush=True)
cv = np.zeros(len(topt)); pn = np.zeros(len(topn))
for a, v in KFold(4, shuffle=True, random_state=1).split(Ft):
    m = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=127, min_child_samples=40, feature_fraction=.25, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, n_jobs=11, seed=2), lgb.Dataset(Ft[a], D_[a]), 1200); cv[v] = m.predict(Ft[v]); pn += m.predict(Fn) / 4
print("    R2 on held-out test rows %.3f, Spearman of copied difference with the true one %.3f" % (1 - np.var(D_ - cv) / np.var(D_), np.corrcoef(rankdata(cv), rankdata(D_))[0, 1]))
t = oo.copy(); t[topn] += pn
for w in (.1, .25, .5, 1): u = oo.copy(); u[topn] += w * pn; print("    ours + %.2f x copied difference: AUC %.6f  %+.6f z=%.2f" % ((w, roc_auc_score(yv, u)) + fl_d.delong(oo, u)))
print("(b) chain steps: the part that is NOT a function of our score, added to ours on the labels", flush=True)
T = {n: rl(pd.read_csv(D / f"{n}.csv").is_fraud.values) for n in ("submission", "n29_anchor18", "n30_lm20", "n32_exact", "n30_consensus", "n30_lm14", "n29_support")}
B = np.digitize(oo, np.quantile(oo, np.linspace(0, 1, 401)[1:-1])); Bt = np.digitize(O, np.quantile(O, np.linspace(0, 1, 401)[1:-1]))
def resid(v, b): return v - np.array([v[b == k].mean() if (b == k).any() else 0 for k in range(b.max() + 1)])[b]
Fo, Fot = np.column_stack([oo, Rn]), np.column_stack([O, Rt])
for a, b in (("n29_anchor18", "n30_lm20"), ("n30_lm20", "n30_consensus"), ("n30_consensus", "n32_exact"), ("n32_exact", "submission"), ("n29_anchor18", "submission")):
    d = resid(T[b] - T[a], Bt); q = np.random.default_rng(0).random(len(d)) < .8
    g = lgb.train(dict(objective="l2", learning_rate=.08, num_leaves=63, min_child_samples=80, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, verbose=-1, n_jobs=11), lgb.Dataset(Fot[q], d[q]), 500); r2 = 1 - np.var(d[~q] - g.predict(Fot[~q])) / np.var(d[~q]); gt = resid(g.predict(Fo), B)
    for w in (1, 5): dl = fl_d.delong(oo, oo + w * gt); print(f"    {a:14s} -> {b:14s} score-free part sd {d.std():.5f} R2 {r2:.2f} | x{w}: AUC change {dl[0]:+.6f} z={dl[1]:.2f}", flush=True)
