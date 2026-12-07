"""Read-only check of the public notebook's CSVs. Run isolated: python -I hedge_check1.py <lib dir>"""
import sys
sys.path.insert(0, sys.argv[1])
import glob, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load
D = ROOT / "external/k_areebbb_small-rank-shift_nov29"
_, y, _ = load(); yv = y.values
fo = np.zeros(len(yv), int)
for k, (a, v) in enumerate(folds(y)): fo[v] = k
s8 = np.load(ROOT / "pool/stackg_v8_oof.npy")
for f in ("n29_support_oof.csv", "n30_oof.csv"):
    d = pd.read_csv(D / f); assert (d.id.values == np.arange(len(yv))).all()
    print(f, d.shape, "folds equal ours:", bool((d.fold.values == fo).all()), "| crosstab max per row:", pd.crosstab(d.fold, fo).values.max(1).tolist())
    for c in d.columns[2:]:
        x = d[c].values.astype(float); u = roc_auc_score(yv, x)
        print(f"   {c:18s} AUC {u:.6f}  distinct {d[c].nunique()}  zero share {(x == 0).mean():.3f}  rank corr with our stack {np.corrcoef(rankdata(x), rankdata(s8))[0, 1]:+.4f}")
print("our v8 nested OOF AUC %.6f" % roc_auc_score(yv, s8))
T = {}
for f in sorted(glob.glob(str(D / "*.csv"))):
    n = os.path.basename(f)[:-4]
    d = pd.read_csv(f)
    if len(d) == 299984: assert (d.id.values == np.arange(699960, 999944)).all(); T[n] = rankdata(d.is_fraud.values)
for n, f in (("ours_v8", "submission_poolg_v8.csv"), ("ours_poolg_v4", "submission_poolg_v4.csv"), ("ours_pool_v4", "submission_pool_v4.csv")): T[n] = rankdata(pd.read_csv(ROOT / f).is_fraud.values)
C = pd.DataFrame({n: t for n, t in T.items()}).corr()
print("\nSpearman with ours (v8) and with their final submission:")
for n in C.index: print(f"   {n:20s} vs v8 {C.loc[n, 'ours_v8']:.5f}   vs their submission.csv {C.loc[n, 'submission']:.6f}")
