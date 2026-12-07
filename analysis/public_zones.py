"""DISPLAY ONLY: zero-fraud regions (rules as described publicly by ahmednourallah) parked below all other rows of the areebbb file.
Also checks the rules fold-honestly on our labels. python -I public_zones.py <lib dir>"""
import sys, itertools
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import BOOL_COLS, CAT_COLS, NUM_COLS, ROOT, folds, load
X, y, it = load(); yv = y.values; tr, te = X[it].reset_index(drop=True), X[~it].reset_index(drop=True)
def base(d):
    r, v = d.merchant_risk_score.values, d.velocity_score.values; c = ((d.cvv_retry_count == 0) & (d.prior_disputes == 0) & (d[BOOL_COLS].sum(axis=1) == 0)).values; nn = (d.is_new_merchant == 0).values
    za = (r < 13.1) | ((v <= 4.1) & (r <= 20)) | (c & (v <= 4.1) & (r <= 33.8)) | ((v <= 6) & (r <= 25) & nn)
    zb = (r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10) & (r <= 13.6)) | (c & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6) & (r <= 25.3)) | ((v <= 10) & (r <= 16.8))))
    return za | zb
def preds(d, q):
    P = []
    for c in NUM_COLS:
        for t in q[c]: P += [(d[c] <= t).values, (d[c] >= t).values]
    for c in CAT_COLS: P += [(d[c] == u).values for u in sorted(X[c].unique())]
    for c in BOOL_COLS: P += [(d[c] == 0).values, (d[c] == 1).values]
    return np.array(P)
def pairs(fit, yf, app, min_n, min_app):
    q = {c: np.unique(np.quantile(fit[c], [.02, .05, .1, .2, .5])) for c in NUM_COLS}; A, B = preds(fit, q), preds(app, q); z = np.zeros(len(app), bool)
    Af = A.astype(np.float32); N = Af @ Af.T; F = Af[:, yf == 1] @ Af[:, yf == 1].T; Bf = B.astype(np.float32); M = Bf @ Bf.T
    for i, j in zip(*np.where(np.triu((N >= min_n) & (F == 0) & (M >= min_app), 1))): z |= B[i] & B[j]
    return z, len(A)
s = np.load(ROOT / "pool/stackg_v12n_oof.npy"); z0 = base(tr); print("fixed rules on train: rows", z0.sum(), "frauds inside", int(yv[z0].sum()), "(the rules were chosen looking at all train rows)")
g, fr = [], 0
for a, v in folds(y):
    z, nP = pairs(tr.iloc[a], yv[a], tr.iloc[v], 750 * .8, 100 * .47); fr += int(yv[v][z].sum()); t = s[v].copy(); t[z] -= 100; g.append(roc_auc_score(yv[v], t) - roc_auc_score(yv[v], s[v]))
print("pair rules, fitted on 4 folds and applied to the 5th:", nP, "predicates; held-out frauds wrongly parked", fr, "AUC change %+.5f" % np.mean(g))
h = pd.read_csv(ROOT / "submission_hedge_areebbb.csv"); zt = base(te); zp, _ = pairs(tr, yv, te, 750, 100)
for nm, z in (("rules", zt), ("rules_pairs", zt | zp)):
    r = rankdata(h.is_fraud.values); r[z] -= len(r) + 1; out = pd.DataFrame({"id": h.id, "is_fraud": rankdata(r) / len(r)}); out.to_csv(ROOT / f"submission_display_{nm}.csv", index=False)
    print(nm, "test rows parked", int(z.sum()), "| rows that actually move below others in their file:", int((rankdata(h.is_fraud.values)[z] > z.sum()).sum()))
