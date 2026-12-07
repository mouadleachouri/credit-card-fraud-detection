"""Per-segment recalibration of the stack logit: LR on [s, s*onehot(seg), onehot(seg)], outer seed-7 CV.
Usage: python l2_seg.py <tag>"""
import sys
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from common import BOOL_COLS, ROOT, load

tag = sys.argv[1]
P = ROOT / "pool"
X, y, is_tr = load(); yv = y.values
s, st = np.load(P / f"stack{tag}_oof.npy"), np.load(P / f"stack{tag}_test.npy")
X = X.drop(columns=["id"]).reset_index(drop=True)
S = pd.DataFrame(index=X.index)
S["clean"] = ((X.cvv_retry_count == 0) & (X.prior_disputes == 0) & (X[BOOL_COLS].sum(axis=1) == 0)).astype(int)
S["nflags"] = X[BOOL_COLS].sum(axis=1).clip(0, 4)
for c in ["merchant_category", "card_type", "auth_method", "channel", "device_type", "cvv_retry_count",
          "prior_disputes", "txn_count_last_24h", "day_of_week"] + BOOL_COLS:
    S[c] = X[c].astype(str)
S["hour"] = X.time_of_day_hour
for c in ["merchant_risk_score", "velocity_score", "amount_usd", "hours_since_last_txn", "distance_from_home_km",
          "account_balance_usd", "card_age_months", "customer_age"]:
    S["q_" + c] = pd.qcut(X[c].rank(method="first"), 10, labels=False)
S["q_stack"] = pd.qcut(pd.Series(np.r_[s, st]).rank(method="first"), 20, labels=False)
Str, Ste = S[is_tr].reset_index(drop=True), S[~is_tr].reset_index(drop=True)
folds = list(StratifiedKFold(5, shuffle=True, random_state=7).split(s, yv))
base = roc_auc_score(yv, s)
print(f"base {base:.6f}")

def run(cols, C=1.0):
    oof = np.zeros(len(yv))
    for a, v in folds:
        oh = OneHotEncoder(handle_unknown="ignore", min_frequency=200).fit(Str.iloc[a][cols])
        mk = lambda idx: (lambda D: sparse.hstack([sparse.csr_matrix(s[idx][:, None]),
                                                   D.multiply(s[idx][:, None]), D]).tocsr())(oh.transform(Str.iloc[idx][cols]))
        m = LogisticRegression(C=C, max_iter=2000).fit(mk(a), yv[a])
        oof[v] = m.decision_function(mk(v))
    return roc_auc_score(yv, oof), oof

for c in S.columns:
    auc, _ = run([c])
    print(f"{c:28s} {auc:.6f} {auc - base:+.6f}", flush=True)
