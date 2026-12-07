"""Digit-prefix target encoding (leak-free, nested in-fold), cached per outer fold.
Each numeric value is written as text with 2 decimals ("42.86"); its prefixes of length 1..7
("4", "42", "42.", "42.8", "42.86", ...) become keys, each target-encoded with smoothing 100.
Rationale: the synthetic generator writes numbers token by token conditioned on the label,
so the label leaves traces in digit-level patterns that a split on the numeric value misses."""

import numpy as np
import pandas as pd

from common import NUM_COLS, ROOT, folds, load
from te_features import te_block

D = ROOT / "cache_digit"
D.mkdir(exist_ok=True)
DEPTHS = range(1, 8)

X, y, is_tr = load()
K = pd.DataFrame(index=X.index)
for c in NUM_COLS:
    s = X[c].map(lambda v: f"{v:.2f}")
    for L in DEPTHS:
        k = s.str[:L]
        # skip depths identical to the previous one for every row (no new information)
        if L > 1 and (k == s.str[: L - 1]).all():
            continue
        K[f"{c}__p{L}"] = k
# also: number of integer digits + last digit, as keys
for c in NUM_COLS:
    s = X[c].map(lambda v: f"{v:.2f}")
    K[f"{c}__len"] = s.str.len().astype(str)
specs = [(c,) for c in K.columns]
print(len(specs), "digit keys")

Ktr, Kte = K[is_tr].reset_index(drop=True), K[~is_tr].reset_index(drop=True)
for k, (a, v) in enumerate(folds(y)):
    Fa, Fv, Ft = te_block(Ktr.iloc[a], y.iloc[a], Ktr.iloc[v], Kte, specs, a=100, seed=k)
    np.savez(D / f"fold{k}.npz", a=Fa.values.astype(np.float32), v=Fv.values.astype(np.float32),
             t=Ft.values.astype(np.float32), cols=np.array(Fa.columns))
    print("fold", k, "done", flush=True)
