"""Distil the public 0.95799 file into a function of inputs we also have on labeled rows, check fidelity on held-out test rows,
then test the copy (and its difference from ours) on the train labels. Run isolated: python -I hedge_check2.py <lib dir>"""
import sys
sys.path.insert(0, sys.argv[1])
import lightgbm as lgb
import numpy as np, pandas as pd
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from common import BOOL_COLS, CAT_COLS, NUM_COLS, ROOT, cat_codes, load
from fastlab import members, yv
import fl_d
D = ROOT / "external/k_areebbb_small-rank-shift_nov29"
rl = lambda v: logit((rankdata(v) - .5) / len(v))
Xn, names, auc, Xt = members(test=True)
s8o, s8t = np.load(ROOT / "pool/stackg_v8_oof.npy"), np.load(ROOT / "pool/stackg_v8_test.npy")
sub = pd.read_csv(D / "submission.csv").is_fraud.values
S, O = rl(sub), rl(s8t)
X, y, it = load(); R = X.drop(columns=["id"]).copy()
for c in CAT_COLS: R[c] = pd.factorize(R[c])[0]
Rn, Rt = R[it].reset_index(drop=True), R[~it].reset_index(drop=True)
top = np.argsort(-auc)[:70].tolist() + [i for i, n in enumerate(names) if n.startswith(("lm:", "sd:", "my:"))]; top = sorted(set(top))
def feats(M, raw, s): return np.column_stack([rl(s), M[:, top], raw.values.astype(np.float32)]).astype(np.float32)
Ft, Fn = feats(Xt, Rt, s8t), feats(Xn, Rn, s8o)
print("members used for the copy:", len(top), "+ our stack score + raw columns", flush=True)
cvp, lin = np.zeros(len(S)), np.zeros(len(S)); full = np.zeros(len(yv)); rid = Ridge(alpha=50.0)
for a, v in KFold(5, shuffle=True, random_state=0).split(Ft):
    r = Ridge(alpha=50.0).fit(Xt[a], S[a]); lin[v] = r.predict(Xt[v])
    la = r.predict(Xt[a]); m = lgb.train(dict(objective="l2", learning_rate=.08, num_leaves=127, min_child_samples=60, feature_fraction=.5, bagging_fraction=.8, bagging_freq=1, verbose=-1, n_jobs=11, seed=1), lgb.Dataset(Ft[a], S[a] - la), 700)
    cvp[v] = lin[v] + m.predict(Ft[v]); full += (r.predict(Xn) + m.predict(Fn)) / 5
def fid(p, nm):
    q = S > np.quantile(S, .8)
    print(f"  copy ({nm}): Spearman with their file {np.corrcoef(rankdata(p), rankdata(S))[0,1]:.5f} | share of (theirs - ours) explained: all rows R2 {1 - np.var(S - p) / np.var(S - O):.3f}, top 20% rows R2 {1 - np.var((S - p)[q]) / np.var((S - O)[q]):.3f}")
print("fidelity on held-out test rows (ours vs theirs Spearman %.5f):" % np.corrcoef(rankdata(O), rankdata(S))[0, 1]); fid(lin, "linear"); fid(cvp, "linear + trees")
np.save(ROOT / "pool/hedge_copy_oof.npy", full); np.save(ROOT / "pool/hedge_copy_test.npy", cvp)
fl_d.yv = yv; ours = rl(s8o)
print("\nTRAIN LABELS (699,960 rows, 11.7k frauds): ours %.6f | copy of their file %.6f | diff %+.6f z=%.2f" % ((roc_auc_score(yv, ours), roc_auc_score(yv, full)) + fl_d.delong(ours, full)))
d = full - ours
for w in (.1, .25, .5, 1): print(f"   ours + {w} x (copy - ours): AUC {roc_auc_score(yv, ours + w * d):.6f}  {'%+.6f z=%.2f' % fl_d.delong(ours, ours + w * d)}")
# is their direction informative at all? score test of (copy - ours) next to our calibrated probability
m = LogisticRegression(C=1e6, tol=1e-8).fit(s8o[:, None], yv); p = m.predict_proba(s8o[:, None])[:, 1]
dd = d - np.average(d, weights=p * (1 - p)); z = ((yv - p) * dd).sum() / np.sqrt((p * (1 - p) * dd ** 2).sum())
print("   does (theirs - ours) point toward the labels? score-test z = %+.2f (a real +0.004 AUC direction would be far above +5)" % z)
