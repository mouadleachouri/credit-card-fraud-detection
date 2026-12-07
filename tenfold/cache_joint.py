"""Joint-key target encodings (leak-free, nested in-fold), meant for the GLM only.
'q:' = decile of the column (computed on train+test, unsupervised)."""

import numpy as np
import pandas as pd

from common import ROOT, folds, load
from te_features import te_block

D = ROOT / "cache_joint"
D.mkdir(exist_ok=True)
X, y, is_tr = load()
Q = X.copy()
for c in ["amount_usd", "merchant_risk_score", "velocity_score", "hours_since_last_txn"]:
    Q[f"q_{c}"] = pd.qcut(X[c].rank(method="first"), 10, labels=False)
PAIRS = [("merchant_category", "merchant_risk_score"), ("is_foreign_transaction", "ip_country_mismatch"),
         ("merchant_category", "q_amount_usd"), ("txn_count_last_24h", "q_velocity_score"),
         ("merchant_category", "customer_age"), ("q_amount_usd", "q_merchant_risk_score"),
         ("q_hours_since_last_txn", "q_velocity_score"), ("customer_age", "q_merchant_risk_score"),
         ("is_new_merchant", "day_of_week"), ("is_ai_generated_scam_attempt", "q_velocity_score"),
         ("customer_age", "card_age_months"), ("time_of_day_hour", "day_of_week"),
         ("txn_count_last_24h", "customer_age")]
Qtr, Qte = Q[is_tr].reset_index(drop=True), Q[~is_tr].reset_index(drop=True)
for k, (a, v) in enumerate(folds(y)):
    Fa, Fv, Ft = te_block(Qtr.iloc[a], y.iloc[a], Qtr.iloc[v], Qte, PAIRS, a=20, seed=k)
    cols = np.array(["glmonly_" + c for c in Fa.columns])
    np.savez(D / f"fold{k}.npz", a=Fa.values.astype(np.float32), v=Fv.values.astype(np.float32),
             t=Ft.values.astype(np.float32), cols=cols)
    print("fold", k, "done", flush=True)
