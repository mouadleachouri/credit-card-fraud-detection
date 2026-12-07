"""Value-count features (unsupervised, train+test): log1p(count) of every exact value, digit prefix
(length-aware), cents and integer part. Stored in the same per-fold format as the TE caches."""

import numpy as np
import pandas as pd

from common import NUM_COLS, ROOT, folds, load

D = ROOT / "cache_cnt"
D.mkdir(exist_ok=True)
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
          "velocity_score", "merchant_risk_score"]

X, y, is_tr = load()
K = {}
for c in NUM_COLS:
    K[f"cnt_{c}"] = X[c].astype(str)
for c in FLOATS:
    s = X[c].map(lambda v: f"{v:.2f}")
    ip, dp = s.str.split(".").str[0], s.str.split(".").str[1]
    K[f"cnt_{c}_cents"] = dp
    K[f"cnt_{c}_int"] = ip
    for L in (1, 2, 3):
        K[f"cnt_{c}_l{L}"] = ip.str.len().astype(str) + "|" + s.str.replace(".", "", regex=False).str[:L]
C = pd.DataFrame({k: np.log1p(v.map(v.value_counts())).astype(np.float32) for k, v in K.items()})
print(C.shape[1], "count features")
Ctr, Cte = C[is_tr].reset_index(drop=True), C[~is_tr].reset_index(drop=True)
for k, (a, v) in enumerate(folds(y)):
    np.savez(D / f"fold{k}.npz", a=Ctr.values[a], v=Ctr.values[v], t=Cte.values, cols=np.array(C.columns))
print("done")
