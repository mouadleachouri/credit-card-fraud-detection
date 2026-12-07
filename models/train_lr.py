"""Additive spline logistic regression (a parametric GAM). Usage: python train_lr.py <name> [C]"""

import sys
import time

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from common import BOOL_COLS, CAT_COLS, folds, load, save

name = sys.argv[1]
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
X, y, is_tr = load()
X["log_amount"] = np.log1p(X.amount_usd)
X["log_bal"] = np.log1p(X.account_balance_usd)
cont = ["log_amount", "hours_since_last_txn", "distance_from_home_km", "card_age_months",
        "customer_age", "log_bal", "velocity_score", "merchant_risk_score"]
disc = CAT_COLS + ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes"]
Xtr, Xte = X[is_tr].reset_index(drop=True), X[~is_tr].reset_index(drop=True)

oof, test, t0 = np.zeros(len(Xtr)), np.zeros(len(Xte)), time.time()
for k, (a, v) in enumerate(folds(y)):
    ct = ColumnTransformer([
        ("s", SplineTransformer(n_knots=16, degree=3, extrapolation="constant"), cont),
        ("o", OneHotEncoder(handle_unknown="ignore"), disc),
        ("b", "passthrough", BOOL_COLS)])
    m = make_pipeline(ct, StandardScaler(with_mean=False), LogisticRegression(C=C, max_iter=5000))
    m.fit(Xtr.iloc[a], y.iloc[a])
    oof[v] = m.predict_proba(Xtr.iloc[v])[:, 1]
    test += m.predict_proba(Xte)[:, 1] / 5
    print(f"  fold {k}: auc={roc_auc_score(y.iloc[v], oof[v]):.5f} t={time.time()-t0:.0f}s", flush=True)
save(name, oof, test, y)
