"""Is there structure in the row order? (a) which members/columns drift along id, (b) adversarial validation by id block,
(c) does y or the stack residual drift, (d) serial dependence between neighbouring rows, with permutation nulls."""
import json
import lightgbm as lgb
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import BOOL_COLS, CAT_COLS, NUM_COLS, ROOT, DATA, load
X, y, it = load(); yv = y.values; n = len(yv); T = X[it].reset_index(drop=True); S = X[~it].reset_index(drop=True)
D = pd.read_csv(ROOT / "pool/fold_fingerprint.csv", index_col=0)
w = (9 * D.SKF10_42 - 4 * D.SKF5_42) / 5
print("10-fold seed-42 trace inside our folds (null ~1), members above 4:", w[w > 4].round(1).to_dict())
print("F by file position (SKF5_noshuf): median %.1f, 5%%..95%% %s" % (D.SKF5_noshuf.median(), np.percentile(D.SKF5_noshuf, [5, 95]).round(1)))
cols = NUM_COLS + CAT_COLS + BOOL_COLS
E = T[cols].copy()
for c in CAT_COLS: E[c] = pd.factorize(E[c])[0]
def Fb(v, b):
    v = np.asarray(v, float); k = b.max() + 1; c = np.bincount(b, minlength=k); m = np.bincount(b, weights=v, minlength=k) / c
    return (c * (m - v.mean()) ** 2).sum() / (k - 1) / v.var()
p = 1 / (1 + np.exp(-np.load(ROOT / "pool/stackg_v8_oof.npy"))); p *= yv.mean() / p.mean()
for nb in (5, 20, 200, 2000):
    b = np.arange(n) * nb // n
    print(f"{nb} id blocks: y F={Fb(yv, b):.2f}  stack score F={Fb(np.log(p), b):.2f}  resid F={Fb((yv - p), b):.2f}  columns:", {c: round(Fb(E[c].rank(), b), 2) for c in cols if Fb(E[c].rank(), b) > 1 + 4 / np.sqrt(nb / 2)})
# adversarial: first vs last fifth of the file
m = np.r_[np.arange(n // 5), np.arange(4 * n // 5, n)]; lab = (m > n // 2).astype(int); o = np.zeros(len(m))
for a, v in StratifiedKFold(5, shuffle=True, random_state=0).split(m, lab):
    g = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=31, verbose=-1, n_jobs=8), lgb.Dataset(E.iloc[m[a]], lab[a]), 200); o[v] = g.predict(E.iloc[m[v]])
print("adversarial AUC first vs last fifth of the train file: %.4f (no drift = 0.500 +- 0.001)" % roc_auc_score(lab, o))
# serial dependence at lag 1..5 for the label, the score and the raw columns
for nm, v in [("y", yv), ("score", pd.Series(p).rank().values), ("resid", yv - p)] + [(c, E[c].rank().values) for c in cols]:
    v = (v - v.mean()) / v.std(); r = [float((v[l:] * v[:-l]).mean()) for l in (1, 2, 3)]
    if max(np.abs(r)) * np.sqrt(n) > 4: print("serial corr", nm, np.round(np.array(r) * np.sqrt(n), 1), "(z)")
print("done serial")
