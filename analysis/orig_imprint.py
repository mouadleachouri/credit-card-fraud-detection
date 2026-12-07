"""Is the original 20k dataset's label information still visible beyond the v8 stack?"""
import itertools
import lightgbm as lgb
import numpy as np, pandas as pd, torch
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer, OneHotEncoder
from sklearn.pipeline import make_pipeline
from common import BOOL_COLS, CAT_COLS, DATA, NUM_COLS, ROOT, load
X, y, it = load(); yv = y.values
og = pd.read_csv(ROOT / "original/credit_card_fraud_2026.csv"); yo = og.is_fraud.astype(int).values
for c in BOOL_COLS: og[c] = og[c].astype(int)
T, S = X[it].reset_index(drop=True), X[~it].reset_index(drop=True)
print("original rows", len(og), "frauds", yo.sum(), "rate %.4f" % yo.mean(), "| synthetic rate %.4f" % yv.mean())
s = np.load(ROOT / "pool/stackg_v8_oof.npy"); p = 1 / (1 + np.exp(-s)); p *= yv.mean() / p.mean()
def z(mask): return (yv[mask].sum() - p[mask].sum()) / np.sqrt((p[mask] * (1 - p[mask])).sum())
print("\ncolumn: share of rows whose value is in an original fraud row only / fraud rate there vs elsewhere / residual z beyond the stack")
for c in NUM_COLS:
    g = og.groupby(c).is_fraud.agg(["sum", "count"]); fr = g.index[(g["sum"] > 0) & (g["sum"] == g["count"])]; le = g.index[g["sum"] == 0]
    if len(g) < 100: continue
    a, b = T[c].isin(fr).values, T[c].isin(le).values
    print(f"  {c:24s} fraud-only values {len(fr):4d}: rows {a.sum():6d} rate {yv[a].mean():.4f} | legit-only rate {yv[b].mean():.4f} | none {yv[~a & ~b].mean() if (~a & ~b).any() else np.nan:.4f} | resid z fraud-values {z(a):+.2f} legit-values {z(b):+.2f}")
# pairs of exact values that occur together in an original fraud row
hit = np.zeros(len(T), int); hl = np.zeros(len(T), int)
big = [c for c in NUM_COLS if og[c].nunique() > 300]
for a, b in itertools.combinations(big, 2):
    kf = set(zip(og[a][yo == 1], og[b][yo == 1])); kl = set(zip(og[a][yo == 0], og[b][yo == 0]))
    t = list(zip(T[a], T[b])); hit += np.array([q in kf for q in t]); hl += np.array([q in kl for q in t])
print("\nrows sharing a value PAIR with an original fraud row:", (hit > 0).sum(), "rate", yv[hit > 0].mean().round(4), "resid z %.2f" % z(hit > 0), "| with an original legit row:", (hl > 0).sum(), "rate", yv[hl > 0].mean().round(4), "resid z %.2f" % z(hl > 0))
# models trained on the original data only
for c in CAT_COLS:
    k = {v: i for i, v in enumerate(sorted(og[c].unique()))}
    for D in (og, T, S): D[c + "_c"] = D[c].map(k).astype(int)
num = NUM_COLS + BOOL_COLS; cat = [c + "_c" for c in CAT_COLS]
P_, Q_ = {}, {}
def put(n, f): P_[n], Q_[n] = f(T), f(S)
for nm, par in (("lgb_d2", dict(max_depth=2, num_leaves=4, n=900)), ("lgb_d4", dict(max_depth=4, num_leaves=12, n=350))):
    n = par.pop("n"); ms = [lgb.train(dict(objective="binary", learning_rate=.03, min_child_samples=40, feature_fraction=.5, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=q, **par), lgb.Dataset(og[num + cat], yo, categorical_feature=cat), n) for q in range(8)]
    put(nm, lambda D, ms=ms: np.mean([m.predict(D[num + cat], raw_score=True) for m in ms], 0))
oh = OneHotEncoder(handle_unknown="ignore").fit(og[CAT_COLS + BOOL_COLS + ["cvv_retry_count", "prior_disputes", "time_of_day_hour"]])
sp = SplineTransformer(n_knots=8, knots="quantile", extrapolation="linear").fit(og[NUM_COLS])
H = lambda D: np.hstack([oh.transform(D[CAT_COLS + BOOL_COLS + ["cvv_retry_count", "prior_disputes", "time_of_day_hour"]]).toarray(), sp.transform(D[NUM_COLS])])
lr = LogisticRegression(C=.2, max_iter=5000, tol=1e-7).fit(H(og), yo); put("glm", lambda D: lr.decision_function(H(D)))
for n in P_: print(f"original-only {n}: AUC on synthetic train {roc_auc_score(yv, P_[n]):.5f}, corr with the stack {np.corrcoef(rankdata(P_[n]), rankdata(s))[0,1]:.4f}")
np.savez(ROOT / "pool/orig_models.npz", **{n + "_oof": P_[n] for n in P_}, **{n + "_test": Q_[n] for n in Q_})
