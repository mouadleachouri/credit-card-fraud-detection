"""Shared helpers: data loading, fixed CV folds, feature engineering, OOF bookkeeping."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "work" / "k10"  # this variant keeps its caches and outputs apart
DATA = REPO / "data"
OUT = ROOT / "preds"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "is_fraud"
N_FOLDS = 5
SEED = 42

CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUM_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]


def load():
    """Return train features, target, test features (raw, with bools as int)."""
    cache = ROOT / "cache.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        tr = pd.read_csv(DATA / "train.csv")
        te = pd.read_csv(DATA / "test.csv")
        df = pd.concat([tr, te], ignore_index=True)
        df.to_parquet(cache)
    for c in BOOL_COLS:
        df[c] = df[c].astype(int)
    is_tr = df[TARGET].notna()
    y = df.loc[is_tr, TARGET].astype(int).reset_index(drop=True)
    X = df.drop(columns=[TARGET])
    return X, y, is_tr.values


def folds(y):
    """10 folds with another seed (decorrelated from the pool's split) + an 11th entry: full refit (the 'val' part is a dummy)."""
    n = len(y)
    return list(StratifiedKFold(10, shuffle=True, random_state=777).split(np.zeros(n), y)) + [(np.arange(n), np.arange(2000))]


def add_features(X):
    """Hand-crafted features computed on train+test jointly (unsupervised, no target)."""
    X = X.copy()
    eps = 1e-3
    X["log_amount"] = np.log1p(X.amount_usd)
    X["log_balance"] = np.log1p(X.account_balance_usd)
    X["amt_over_bal"] = X.amount_usd / (X.account_balance_usd + eps)
    X["vel_per_txn"] = X.velocity_score / (X.txn_count_last_24h + 1)
    X["txn_per_hour"] = X.txn_count_last_24h / (X.hours_since_last_txn + eps)
    X["dist_per_hour"] = X.distance_from_home_km / (X.hours_since_last_txn + eps)
    X["n_flags"] = X[BOOL_COLS].sum(axis=1)
    X["risk_x_vel"] = X.merchant_risk_score * X.velocity_score
    X["night"] = X.time_of_day_hour.isin([0, 1, 2, 3, 4, 5]).astype(int)
    X["age_minus_card"] = X.customer_age * 12 - X.card_age_months
    X["amt_cents"] = np.round(X.amount_usd * 100) % 100
    X["amt_is_round"] = (X.amt_cents == 0).astype(int)
    X["bal_cents"] = np.round(X.account_balance_usd * 100) % 100
    # frequency encodings (computed on train+test)
    for c in NUM_COLS + CAT_COLS:
        X[f"cnt_{c}"] = X[c].map(X[c].value_counts()).astype(np.int32)
    return X


def cat_codes(X, cols=CAT_COLS):
    X = X.copy()
    for c in cols:
        X[c] = X[c].astype("category")
    return X


def save(name, oof, test, y):
    auc = roc_auc_score(y, oof)
    np.save(OUT / f"{name}_oof.npy", oof)
    np.save(OUT / f"{name}_test.npy", test)
    with open(ROOT / "results.tsv", "a") as f:
        f.write(f"{name}\t{auc:.6f}\n")
    print(f"[{name}] OOF AUC = {auc:.6f}")
    return auc
