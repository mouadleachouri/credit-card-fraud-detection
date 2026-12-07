"""Systematic search for 'zero-fraud zones' (regions where the generator never produces fraud).
A candidate region is selected on the training folds when it contains 0 frauds although the model
expects >= MIN_EXP frauds there; then validation-fold rows in selected regions are pushed to the
bottom of the ranking and the AUC change is measured on the validation fold only.
Usage: python zones.py <oof_name> [min_exp ...]"""

import itertools
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import BOOL_COLS, CAT_COLS, NUM_COLS, OUT, folds, load

name = sys.argv[1]
MIN_EXPS = [float(x) for x in sys.argv[2:]] or [3, 5, 8]
X, y, is_tr = load()
tr = X[is_tr].reset_index(drop=True)
yv = y.values
p = np.load(OUT / f"{name}_oof.npy")


def keys_table(df):
    """Integer-coded candidate key columns: exact values, digit prefixes, cents, discrete pairs."""
    K = {}
    for c in NUM_COLS:
        s = df[c].map(lambda v: f"{v:.2f}")
        K[f"{c}=exact"] = s
        for L in range(1, 6):
            K[f"{c}=p{L}"] = s.str.len().astype(str) + "|" + s.str[:L]
        K[f"{c}=cents"] = s.str[-2:]
    disc = CAT_COLS + BOOL_COLS + ["txn_count_last_24h", "cvv_retry_count", "prior_disputes",
                                   "time_of_day_hour", "day_of_week"]
    for a, b in itertools.combinations(disc, 2):
        K[f"{a}&{b}"] = df[a].astype(str) + "|" + df[b].astype(str)
    return pd.DataFrame({k: pd.factorize(v)[0] for k, v in K.items()})


K = keys_table(tr)
print("candidate key families:", K.shape[1])

res = {m: [] for m in MIN_EXPS}
base = []
for f, (a, v) in enumerate(folds(y)):
    in_zone = {m: np.zeros(len(v), bool) for m in MIN_EXPS}
    nz = {m: 0 for m in MIN_EXPS}
    for col in K.columns:
        ka, kv = K[col].values[a], K[col].values[v]
        st = pd.DataFrame({"k": ka, "y": yv[a], "p": p[a]}).groupby("k").agg(f=("y", "sum"), e=("p", "sum"))
        for m in MIN_EXPS:
            z = st.index[(st.f == 0) & (st.e >= m)]
            if len(z):
                nz[m] += len(z)
                in_zone[m] |= np.isin(kv, z)
    # 1-D tails below the smallest / above the largest fraud value in the training folds
    for c in NUM_COLS:
        xa, xv = tr[c].values[a], tr[c].values[v]
        lo, hi = xa[yv[a] == 1].min(), xa[yv[a] == 1].max()
        for m in MIN_EXPS:
            if p[a][xa < lo].sum() >= m:
                in_zone[m] |= xv < lo
            if p[a][xa > hi].sum() >= m:
                in_zone[m] |= xv > hi
    b = roc_auc_score(yv[v], p[v])
    base.append(b)
    line = f"fold {f}: base {b:.6f}"
    for m in MIN_EXPS:
        q = p[v].copy()
        q[in_zone[m]] = -1
        res[m].append(roc_auc_score(yv[v], q))
        line += f" | min_exp={m}: zones={nz[m]} rows={in_zone[m].sum()} frauds={yv[v][in_zone[m]].sum()} gain={res[m][-1]-b:+.6f}"
    print(line, flush=True)
for m in MIN_EXPS:
    g = np.array(res[m]) - np.array(base)
    print(f"min_exp={m}: mean gain {g.mean():+.6f}, folds improved {int((g > 0).sum())}/5")
