"""Zero-fraud zones Z1-Z3 (Z4 is fragile under refit). Fold-honest check on an OOF vector, and
application to a test score vector (edges fitted on all train rows).
Usage: python zones_final.py <oof.npy> <test.npy> <out_submission.csv>"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import BOOL_COLS, DATA, folds, load

X, y, is_tr = load()
yv = y.values


def masks(df):
    clean = ((df.cvv_retry_count == 0) & (df.prior_disputes == 0) & (df[BOOL_COLS].sum(1) == 0)).values
    v, m = df.velocity_score.values, df.merchant_risk_score.values
    allr = np.ones(len(df), bool)
    return [(allr, None), (allr, 4.1), (clean, 4.1)], m, v  # Z1, Z2, Z3 structures


def zone_rows(df_fit, y_fit, df_apply):
    """For each zone structure, the merchant_risk edge = smallest fraud value inside it (fit rows)."""
    sf, mf, vf = masks(df_fit)
    sa, ma, va = masks(df_apply)
    z = np.zeros(len(df_apply), bool)
    for (bf, vc), (ba, _) in zip(sf, sa):
        inf = bf & ((vf <= vc) if vc else True)
        ina = ba & ((va <= vc) if vc else True)
        edge = mf[inf & (y_fit == 1)].min()
        z |= ina & (ma < edge)
    return z


tr = X[is_tr].reset_index(drop=True)
te = X[~is_tr].reset_index(drop=True)
oof, test = np.load(sys.argv[1]), np.load(sys.argv[2])
g = []
for a, v in folds(y):
    z = zone_rows(tr.iloc[a], yv[a], tr.iloc[v])
    q = oof[v].copy()
    q[z] = q.min() - 1
    g.append(roc_auc_score(yv[v], q) - roc_auc_score(yv[v], oof[v]))
print(f"fold-honest zone gain on this OOF: {np.mean(g):+.6f}  per fold {np.round(g, 6).tolist()}")
zt = zone_rows(tr, yv, te)
r = rankdata(test)
r[zt] = r[zt] - len(r) - 1  # below every non-zone row, keep order inside zones
score = rankdata(r) / len(r)
ids = pd.read_csv(DATA / "test.csv", usecols=["id"]).id
pd.DataFrame({"id": ids, "is_fraud": score}).to_csv(sys.argv[3], index=False)
print(f"test zone rows: {zt.sum()}  -> wrote {sys.argv[3]}")
