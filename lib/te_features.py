"""Leak-free target encoding: for each outer fold, TE of the training part is computed with inner
folds; the validation part and the test set use the full training part's statistics."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def _key(df, cols):
    if len(cols) == 1:
        return df[cols[0]].astype(str).values
    key = df[cols[0]].astype(str)
    for c in cols[1:]:
        key = key + "|" + df[c].astype(str)
    return key.values


def _encode(k_fit, y_fit, k_apply, a, prior):
    g = pd.DataFrame({"k": k_fit, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
    s = (g["sum"] + a * prior) / (g["count"] + a)
    return pd.Series(k_apply).map(s).fillna(prior).values


def te_block(Xa, ya, Xv, Xte, specs, a=20, inner=5, seed=0):
    """specs: list of column tuples. Returns (Fa, Fv, Fte) DataFrames of TE features."""
    ya = np.asarray(ya)
    prior = ya.mean()
    Fa, Fv, Ft = {}, {}, {}
    skf = StratifiedKFold(inner, shuffle=True, random_state=seed)
    inner_idx = list(skf.split(np.zeros(len(ya)), ya))
    for cols in specs:
        name = "te_" + "__".join(cols)
        ka, kv, kt = _key(Xa, cols), _key(Xv, cols), _key(Xte, cols)
        fa = np.zeros(len(ka))
        for i, j in inner_idx:
            fa[j] = _encode(ka[i], ya[i], ka[j], a, prior)
        Fa[name] = fa
        Fv[name] = _encode(ka, ya, kv, a, prior)
        Ft[name] = _encode(ka, ya, kt, a, prior)
    return pd.DataFrame(Fa, index=Xa.index), pd.DataFrame(Fv, index=Xv.index), pd.DataFrame(Ft, index=Xte.index)
