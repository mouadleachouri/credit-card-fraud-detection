"""Integer key codes for the mixed model: exact values, char prefixes, GPT-2 token prefixes, suffixes, quantile bins, pairs.
Saves glmm_keys.npz (codes int32 [n_total, G], group names). Unsupervised (train + test strings only)."""
import itertools
import numpy as np, pandas as pd
from tokenizers import Tokenizer
from common import BOOL_COLS, CAT_COLS, DATA, NUM_COLS, ROOT
tr = pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False); te = pd.read_csv(DATA / "test.csv", dtype=str, keep_default_na=False)
R = pd.concat([tr, te], ignore_index=True); n = len(R)
tok = Tokenizer.from_file(str(next((ROOT / "external").glob("k_davutkursun*tpu*/hf/*tokenizer.json"))))
K, names = [], []
def add(nm, codes):
    codes = np.asarray(codes); u = codes.max() + 1
    if u > 1: K.append(codes.astype(np.int32)); names.append(nm)
f = lambda s: pd.factorize(s)[0]
coarse, fine = {}, {}
for c in NUM_COLS:
    s = R[c]; u, inv = np.unique(s.values, return_inverse=True); us = pd.Series(u); x = us.astype(float).values
    nu = len(u); print(c, nu, "values, e.g.", list(u[:3]))
    add(f"{c}|exact", inv)
    ip = us.str.split(".").str[0]; dp = us.str.split(".").str[1].fillna("")
    v = x[inv]
    if nu > 30:
        for q in (20, 100): add(f"{c}|q{q}", f(pd.qcut(v, q, duplicates="drop", labels=False)))
        L = us.str.len(); li = ip.str.len().astype(str)
        for p in range(1, min(7, int(L.max()))): add(f"{c}|pre{p}", f(li + ":" + us.str[:p])[inv])
        add(f"{c}|int", f(ip)[inv]); add(f"{c}|last", f(us.str[-1])[inv]); add(f"{c}|last2", f(us.str[-2:])[inv])
        if (dp != "").any(): add(f"{c}|dec", f(dp)[inv])
        T = [e.ids for e in tok.encode_batch([" " + w for w in u], add_special_tokens=False)]
        for p in (1, 2, 3): add(f"{c}|tok{p}", f(pd.Series([tuple(t[:p]) for t in T]))[inv])
        add(f"{c}|toklast", f(pd.Series([t[-1] for t in T]))[inv]); add(f"{c}|ntok", f(pd.Series([len(t) for t in T]))[inv])
    coarse[c] = inv if nu <= 10 else f(pd.qcut(v, 8, duplicates="drop", labels=False))
    fine[c] = inv if nu <= 30 else f(pd.qcut(v, 25, duplicates="drop", labels=False))
for c in CAT_COLS + BOOL_COLS:
    k = f(R[c]); add(f"{c}|exact", k); coarse[c] = fine[c] = k
for a, b in itertools.combinations(list(coarse), 2):
    add(f"P8:{a}x{b}", f(coarse[a].astype(np.int64) * 1000 + coarse[b]))
top = ["amount_usd", "distance_from_home_km", "velocity_score", "merchant_risk_score", "hours_since_last_txn", "txn_count_last_24h", "account_balance_usd", "time_of_day_hour", "merchant_category", "channel", "auth_method"]
for a, b in itertools.combinations(top, 2): add(f"P25:{a}x{b}", f(fine[a].astype(np.int64) * 1000 + fine[b]))
C = np.column_stack(K); np.savez(ROOT / "glmm_keys.npz", codes=C, names=np.array(names))
print(C.shape, "groups", len(names), "total levels", int((C.max(0) + 1).sum()))
