"""Average our stack with independently built nested stacks. python -I avg_stacks.py <lib dir>"""
import sys, itertools
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load
import fl_d
_, y, _ = load(); yv = y.values; fl_d.yv = yv; n, nt = len(yv), 299984; E, P = ROOT / "external", ROOT / "pool"
fo = np.zeros(n, int)
for k, (a, v) in enumerate(folds(y)): fo[v] = k
O, T = {}, {}
rl = lambda v: logit((rankdata(v) - .5) / len(v))
def put(k, o, t):
    o, t = np.asarray(o, float).ravel(), np.asarray(t, float).ravel(); assert o.shape == (n,) and t.shape == (nt,) and np.isfinite(o).all() and np.isfinite(t).all(), k
    O[k], T[k] = rl(o), rl(t)
for k in ("v8", "v12", "v12clean"): put(k, np.load(P / f"stackg_{k}n_oof.npy"), np.load(P / f"stackg_{k}n_test.npy"))
d = E / "k_davut_wall"; o, t = pd.read_csv(d / "oof_wall_stack.csv"), pd.read_csv(d / "test_wall_stack.csv"); print("davut", list(o.columns), list(t.columns)); assert (o.id.values == np.arange(n)).all() and (t.id.values == np.arange(n, n + nt)).all()
if "fold" in o: print("  davut folds equal ours:", bool((o.fold.values == fo).all()))
oc = [c for c in o.columns if c not in ("id", "fold", "is_fraud", "y", "target")]; tc = [c for c in t.columns if c != "id"]
for c in oc:
    print("   ", c, round(roc_auc_score(yv, o[c]), 6))
main = [c for c in oc if c in tc]; put("davut", o[(main or oc)[0]], t[(main or tc)[0]]); print("  using", (main or oc)[0])
d = E / "k_dhananjay_part3/oof"; put("dhan", np.load(d / "18_wide_stack_oof.npy", allow_pickle=False), np.load(d / "18_wide_stack_test.npy", allow_pickle=False))
d = E / "k_dariush_145"; put("dariush", np.load(d / "stack_oof.npy", allow_pickle=False), np.load(d / "stack_test.npy", allow_pickle=False))
d = E / "k_sameer_wide"; o, t = pd.read_csv(d / "oof.csv"), pd.read_csv(d / "submission.csv"); print("sameer", list(o.columns), [round(roc_auc_score(yv, o[c]), 6) for c in o.columns if c not in ("id", "fold")]); c = [c for c in o.columns if c not in ("id", "fold", "is_fraud")] or ["is_fraud"]; put("sameer", o[c[0]], t.is_fraud)
g = E / "goodpjw2008_s6e11-fraud-series-artifacts"; put("wideLM", np.load(next(g.rglob("wide_lm_stack_nested.npy")), allow_pickle=False), np.load(next(g.rglob("wide_lm_stack_test.npy")), allow_pickle=False))
K = list(O); print("\nAUC:", {k: round(roc_auc_score(yv, O[k]), 6) for k in K})
top = {k: None for k in K}
Co, Ct = np.corrcoef([O[k] for k in K]), np.corrcoef([T[k] for k in K])
print("1-corr x1e4 (rank-logit), OOF:\n", pd.DataFrame(((1 - Co) * 1e4).round(1), K, K).to_string(), "\ntest:\n", pd.DataFrame(((1 - Ct) * 1e4).round(1), K, K).to_string())
b = O["v12"]
for k in K[3:]:
    print(k, " ".join("w%.1f %+.6f(z%.1f)" % ((w,) + fl_d.delong(b, (1 - w) * b + w * O[k])) for w in (.1, .2, .3, .5)))
def mean(ks, w0): return w0 * b + (1 - w0) * sum(O[k] for k in ks) / len(ks)
for ks in (["davut", "dhan"], ["davut", "wideLM"], ["davut", "dhan", "sameer"], ["davut", "dhan", "sameer", "wideLM"], ["davut", "dhan", "sameer", "wideLM", "dariush"]):
    print("v12 +", ks, " ".join("w_own %.1f %+.6f(z%.1f)" % ((w,) + fl_d.delong(b, mean(ks, w))) for w in (.8, .7, .6, .5)))
np.savez(P / "stacks_all.npz", names=np.array(K), oof=np.column_stack([O[k] for k in K]), test=np.column_stack([T[k] for k in K]))
