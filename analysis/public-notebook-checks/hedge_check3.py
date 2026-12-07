"""(1) Under OUR calibrated test probabilities, how would their file score, and how surprising is +0.0047 on a public fifth of the
test set? (2) Is each step of their public-score chain (file_k+1 - file_k) a function of the inputs, and does it point to the labels?"""
import sys
sys.path.insert(0, sys.argv[1])
import lightgbm as lgb
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from common import CAT_COLS, ROOT, load
from fastlab import yv
D = ROOT / "external/k_areebbb_small-rank-shift_nov29"
rl = lambda v: logit((rankdata(v) - .5) / len(v))
s8o, s8t = np.load(ROOT / "pool/stackg_v8_oof.npy"), np.load(ROOT / "pool/stackg_v8_test.npy")
m = LogisticRegression(C=1e6, tol=1e-8).fit(s8o[:, None], yv); pt = m.predict_proba(s8t[:, None])[:, 1]
print("our calibrated test fraud rate %.5f (train %.5f)" % (pt.mean(), yv.mean()))
T = {n: pd.read_csv(D / f"{n}.csv").is_fraud.values for n in ("submission", "n29_anchor18", "n30_lm20", "n32_exact", "n30_consensus")}
for n, f in (("ours_v8", "submission_poolg_v8.csv"),): T[n] = pd.read_csv(ROOT / f).is_fraud.values
def wauc(s, w1, w0):                                                                   # expected AUC with soft positives w1 and negatives w0
    o = np.argsort(s, kind="stable"); s, w1, w0 = s[o], w1[o], w0[o]
    u, i = np.unique(s, return_inverse=True); b1, b0 = np.bincount(i, weights=w1), np.bincount(i, weights=w0); c0 = np.cumsum(b0)
    return (b1 * (c0 - b0 / 2)).sum() / (w1.sum() * w0.sum())
E = {n: wauc(s, pt, 1 - pt) for n, s in T.items()}
print("expected AUC if our probabilities are right:", {n: round(e, 5) for n, e in E.items()})
rng = np.random.default_rng(0); gap = []
so, ss = rankdata(T["ours_v8"]), rankdata(T["submission"])
for _ in range(300):
    ix = rng.permutation(len(pt))[:60000]; yy = rng.random(60000) < pt[ix]
    gap.append(wauc(ss[ix], yy.astype(float), 1. - yy) - wauc(so[ix], yy.astype(float), 1. - yy))
g = np.array(gap); print("public-set gap (theirs - ours) if our probabilities are right: mean %+.4f, sd %.4f -> their observed +0.0047 is %.1f sd above" % (g.mean(), g.std(), (0.95799 - 0.95324 - g.mean()) / g.std()))
# chain steps
X, y, it = load(); R = X.drop(columns=["id"]).copy()
for c in CAT_COLS: R[c] = pd.factorize(R[c])[0]
Rn, Rt = R[it].reset_index(drop=True), R[~it].reset_index(drop=True)
Fo, Ft = np.column_stack([rl(s8o), Rn.values.astype(np.float32)]).astype(np.float32), np.column_stack([rl(s8t), Rt.values.astype(np.float32)]).astype(np.float32)
p = m.predict_proba(s8o[:, None])[:, 1]; h = p * (1 - p)
steps = [("n29_anchor18", "n30_lm20"), ("n30_lm20", "n30_consensus"), ("n30_consensus", "n32_exact"), ("n32_exact", "submission"), ("n29_anchor18", "submission")]
print("\nchain step: how much of it is a function of our inputs (held-out R2), and its score-test z on the labels (0 = no information)")
for a, b in steps:
    d = rl(T[b]) - rl(T[a]);
    if np.std(d) < 1e-9: print(f"  {a} -> {b}: identical"); continue
    q = np.random.default_rng(0).random(len(d)) < .8
    g_ = lgb.train(dict(objective="l2", learning_rate=.08, num_leaves=63, min_child_samples=80, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, verbose=-1, n_jobs=11), lgb.Dataset(Ft[q], d[q]), 500)
    r2 = 1 - np.var(d[~q] - g_.predict(Ft[~q])) / np.var(d[~q]); gt = g_.predict(Fo); gt = gt - np.average(gt, weights=h)
    print(f"  {a:14s} -> {b:14s} rows moved {(np.abs(d) > 1e-9).mean():.3f}, sd of the move {d.std():.4f}, reproducible R2 {r2:.3f}, score-test z on labels {((yv - p) * gt).sum() / np.sqrt((h * gt ** 2).sum()):+.2f}")
