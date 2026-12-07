"""Second family of digit keys (leak-free nested TE, cached per fold):
suffix keys (cents, last digit), integer part, significant-digit prefixes, integer-part length,
exact values at a low smoothing (m=5), membership of the value in the original dataset's pool,
and a few joint keys (pairs of exact values)."""

import numpy as np
import pandas as pd

from common import NUM_COLS, ROOT, folds, load
from te_features import te_block

D = ROOT / "cache_digit2"
D.mkdir(exist_ok=True)
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
          "velocity_score", "merchant_risk_score"]

X, y, is_tr = load()
orig = pd.read_csv(ROOT / "original" / "credit_card_fraud_2026.csv")
K = pd.DataFrame(index=X.index)
for c in FLOATS:
    s = X[c].map(lambda v: f"{v:.2f}")
    ip, dp = s.str.split(".").str[0], s.str.split(".").str[1]
    sig = s.str.replace(".", "", regex=False).str.lstrip("0")
    K[f"{c}__cents"] = dp
    K[f"{c}__last"] = dp.str[-1]
    K[f"{c}__int"] = ip
    K[f"{c}__ilen_last"] = ip.str.len().astype(str) + "|" + dp.str[-1]
    for L in (1, 2, 3):
        K[f"{c}__sig{L}"] = ip.str.len().astype(str) + "|" + sig.str[:L]
    K[f"{c}__orig"] = X[c].isin(set(orig[c])).astype(int).astype(str) + "|" + ip.str.len().astype(str)
for c in NUM_COLS:
    K[f"{c}__exact5"] = X[c].astype(str)
pairs = [("amount_usd", "merchant_category"), ("account_balance_usd", "customer_age"),
         ("merchant_risk_score", "velocity_score"), ("amount_usd", "account_balance_usd")]
for c1, c2 in pairs:
    K[f"{c1}__X__{c2}"] = X[c1].astype(str) + "|" + X[c2].astype(str)
smooth = {c: (5 if c.endswith("exact5") else 100) for c in K.columns}
print(len(K.columns), "keys")

Ktr, Kte = K[is_tr].reset_index(drop=True), K[~is_tr].reset_index(drop=True)
for k, (a, v) in enumerate(folds(y)):
    parts = []
    for m in sorted(set(smooth.values())):
        specs = [(c,) for c in K.columns if smooth[c] == m]
        parts.append(te_block(Ktr.iloc[a], y.iloc[a], Ktr.iloc[v], Kte, specs, a=m, seed=k))
    Fa, Fv, Ft = (pd.concat([p[i] for p in parts], axis=1) for i in range(3))
    np.savez(D / f"fold{k}.npz", a=Fa.values.astype(np.float32), v=Fv.values.astype(np.float32),
             t=Ft.values.astype(np.float32), cols=np.array(Fa.columns))
    print("fold", k, "done", flush=True)
