"""Precompute leak-free single-column TE features for each outer fold and cache them to disk."""

import numpy as np

from common import ROOT, folds, load
from te_features import te_block

HIGH = ["account_balance_usd", "amount_usd", "hours_since_last_txn", "distance_from_home_km",
        "merchant_risk_score", "velocity_score", "customer_age", "card_age_months"]
SPECS = [(c,) for c in HIGH]
D = ROOT / "cache_te"
D.mkdir(exist_ok=True)

X, y, is_tr = load()
Xtr, Xte = X[is_tr].reset_index(drop=True), X[~is_tr].reset_index(drop=True)
for k, (a, v) in enumerate(folds(y)):
    Fa, Fv, Ft = te_block(Xtr.iloc[a], y.iloc[a], Xtr.iloc[v], Xte, SPECS, seed=k)
    np.savez(D / f"fold{k}.npz", a=Fa.values, v=Fv.values, t=Ft.values, cols=np.array(Fa.columns))
    print("fold", k, "done", flush=True)
