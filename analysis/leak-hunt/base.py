import os, sys
os.environ["OMP_NUM_THREADS"] = "4"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[2]  # repo root
C = R / "work"
NUM = ["amount_usd","hours_since_last_txn","txn_count_last_24h","distance_from_home_km","card_age_months","customer_age","account_balance_usd","cvv_retry_count","velocity_score","time_of_day_hour","day_of_week","merchant_risk_score","prior_disputes"]
CAT = ["merchant_category","card_type","auth_method","channel","device_type"]
BOOL = ["is_foreign_transaction","is_new_merchant","used_vpn","ip_country_mismatch","billing_shipping_mismatch","is_ai_generated_scam_attempt"]
N = 699960
def strs():
    p = C / "agent_leak/str.parquet"
    if p.exists(): return pd.read_parquet(p)
    tr = pd.read_csv(R/"data/train.csv", dtype=str, keep_default_na=False); te = pd.read_csv(R/"data/test.csv", dtype=str, keep_default_na=False)
    a = pd.concat([tr, te], ignore_index=True).drop(columns=["is_fraud"])
    for c in a.columns: a[c] = a[c].astype("category")
    a.to_parquet(p); return a
def y(): return pd.read_csv(R/"data/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
def prob(Y):
    from sklearn.linear_model import LogisticRegression
    s = np.load(C/"pool/stackg_v8_oof.npy")
    X = np.column_stack([s, s*s/10, np.maximum(s+2,0), np.maximum(s,0)])
    m = LogisticRegression(C=1e6, tol=1e-9, max_iter=2000).fit(X, Y); return m.predict_proba(X)[:,1], s
def z(mask, Y, p):
    v = (p[mask]*(1-p[mask])).sum(); return (Y[mask].sum()-p[mask].sum())/np.sqrt(v+1e-12), int(mask.sum()), int(Y[mask].sum()), float(p[mask].sum())
def chi(code, Y, p, mv=3):
    n = code.max()+1; O,E,V = (np.bincount(code, weights=w, minlength=n) for w in (Y,p,p*(1-p))); ok = V>=mv
    df = ok.sum(); 
    return ((((O-E)[ok]**2/V[ok]).sum()-df)/np.sqrt(2*df) if df>1 else 0.0), int(df)
def score(x, Y, p):
    x = np.asarray(x, float); h = p*(1-p); x = x-(x*h).sum()/h.sum(); return ((Y-p)*x).sum()/np.sqrt((h*x*x).sum()+1e-12)
