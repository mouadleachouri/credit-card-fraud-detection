"""Cross-field pooled token rates (leak-free, nested in-fold), cached per fold.
Values are taken as written in the CSV (dtype=str), split into GPT-2 tokens.
Groups (token key shared across the fields of a pool):
  POOL2 = amount, hours, distance, balance : decimals string, first decimal digit
  POOL1 = velocity, merchant_risk          : decimals string, last integer token
pool rate  = (sum_fields s + prior*50) / (sum_fields n + 50)
field rate = (s_j + 2000*pool) / (n_j + 2000)
Markov key per POOL2 field: last integer token | decimals, shrunk to the field rate with m=200."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from transformers import GPT2TokenizerFast

from common import DATA, ROOT, folds, load

D = ROOT / "cache_pooled"
D.mkdir(exist_ok=True)
POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
POOL1 = ["velocity_score", "merchant_risk_score"]

_, y, is_tr = load()
raw = pd.concat([pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False),
                 pd.read_csv(DATA / "test.csv", dtype=str, keep_default_na=False)], ignore_index=True)
tok = GPT2TokenizerFast.from_pretrained("gpt2")


def parts(col):
    s = raw[col]
    ip = s.str.split(".").str[0]
    dp = s.str.split(".").str[1].fillna("")
    u = ip.unique()
    last = dict(zip(u, [tok.convert_ids_to_tokens(tok.encode(" " + v))[-1] for v in u]))
    return ip.map(last), dp


P = {c: parts(c) for c in POOL2 + POOL1}
# (group name, fields, key builder); keys are strings shared across the fields of the group
groups = [("p2dec", POOL2, lambda c: P[c][1]), ("p2d1", POOL2, lambda c: P[c][1].str[:1]),
          ("p1dec", POOL1, lambda c: P[c][1]), ("p1last", POOL1, lambda c: P[c][0])]
codes = {}
for gname, fields, kf in groups:
    allk = pd.concat([kf(c) for c in fields], ignore_index=True)
    cod = pd.factorize(allk)[0].reshape(len(fields), -1)
    for j, c in enumerate(fields):
        codes[(gname, c)] = cod[j]
mk = {c: pd.factorize(P[c][0] + "|" + P[c][1])[0] for c in POOL2}
NK = 1 + max(max(v.max() for v in codes.values()), max(v.max() for v in mk.values()))


def encode(fit, app, yy):
    """Features for rows `app` using labels of rows `fit` (indices into the full train+test arrays)."""
    prior = yy[fit].mean()
    out = {}
    for gname, fields, _ in groups:
        S = sum(np.bincount(codes[(gname, c)][fit], weights=yy[fit], minlength=NK) for c in fields)
        N = sum(np.bincount(codes[(gname, c)][fit], minlength=NK) for c in fields)
        pool = (S + prior * 50) / (N + 50)
        for c in fields:
            s = np.bincount(codes[(gname, c)][fit], weights=yy[fit], minlength=NK)
            n = np.bincount(codes[(gname, c)][fit], minlength=NK)
            fr = (s + 2000 * pool) / (n + 2000)
            out[f"{gname}_{c}"] = fr[codes[(gname, c)][app]]
            if gname == "p2dec":  # Markov key shrunk to this field's decimal rate
                s2 = np.bincount(mk[c][fit], weights=yy[fit], minlength=NK)
                n2 = np.bincount(mk[c][fit], minlength=NK)
                base = np.zeros(NK)
                base_rows = fr[codes[(gname, c)]]  # field rate per row
                # per-Markov-key base rate: mean field rate of its rows (keys nest the decimals)
                base[mk[c]] = base_rows
                out[f"markov_{c}"] = ((s2 + 200 * base) / (n2 + 200))[mk[c][app]]
    return pd.DataFrame(out).astype(np.float32)


ntr = int(is_tr.sum())
yy = np.r_[y.values, np.zeros(len(raw) - ntr)].astype(float)
test = np.arange(ntr, len(raw))
for k, (a, v) in enumerate(folds(y)):
    Fa = np.zeros((len(a), 0))
    parts_a = []
    inner = StratifiedKFold(5, shuffle=True, random_state=k).split(np.zeros(len(a)), y.values[a])
    Fa = None
    for i, j in inner:
        e = encode(a[i], a[j], yy)
        if Fa is None:
            Fa = pd.DataFrame(np.zeros((len(a), e.shape[1]), np.float32), columns=e.columns)
        Fa.iloc[j] = e.values
    Fv, Ft = encode(a, v, yy), encode(a, test, yy)
    np.savez(D / f"fold{k}.npz", a=Fa.values, v=Fv.values, t=Ft.values, cols=np.array(Fa.columns))
    print("fold", k, "done", Fa.shape[1], "features", flush=True)
