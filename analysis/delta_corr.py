"""Are the (refit - fold mean) corrections of different recipes the same signal? Real test set."""
import glob, os
import numpy as np, pandas as pd
from common import ROOT
E = ROOT / "external"; L = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
D, base = {}, {}
def put(n, refit, fm, logit_in=False):
    a, b = (refit, fm) if logit_in else (L(refit), L(fm))
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel(); D[n] = a - b; base[n] = b
t = pd.read_csv(E / "next2060_s6e11-next2060-oof_nov28/test.csv")
for c in ("glmboost", "glmboost_pair", "glmboost_cnt", "glmboost_pair_cnt"): put("nx:" + c, t[c + "_refit3"].values, t[c].values)
d = str(E / "k_megayak_s6e11-per-value-digit-te-shallow-tree-stack") + "/"
for f in sorted(glob.glob(d + "refit_*.npy")):
    n = os.path.basename(f)[6:-4]; r, fm = np.load(f, allow_pickle=False), np.load(d + f"foldavg_{n}.npy", allow_pickle=False); put("mk:" + n, r, fm, bool((fm < 0).any() or (fm > 1).any()))
g, gt = str(E / "goodpjw2008_s6e11-fraud-series-artifacts") + "/", str(next(E.glob("goodpjw2008_s6e11-oof-bank"))) + "/"
for f in sorted(glob.glob(g + "*_full.npy")):
    n = os.path.basename(f)[:-9]; ts = [p for p in glob.glob(gt + "**/test_" + n + ".npy", recursive=True)] + [p for p in (g + n + "_test.npy",) if os.path.exists(p)]
    for p in ts[:1]:
        fm, r = np.load(p, allow_pickle=False).astype(float).ravel(), np.load(f, allow_pickle=False).astype(float).ravel()
        if fm.shape == r.shape and not np.allclose(fm, r): put("gp:" + n, r, fm, bool((fm < 0).any() or (fm > 1).any()))
        elif fm.shape == r.shape: print("same test file:", n)
for tag in ("a5", "b5"):
    p = ROOT / f"preds/glmmK_{tag}.npz"
    if p.exists(): z = np.load(p); put("glmm:" + tag, z["refit"], z["fmean"], True)
st = np.load(ROOT / "pool/stackg_v8_test.npy"); reg = st > np.quantile(st, .8)
K = list(D); print(K)
A = np.column_stack([D[k][reg] for k in K]); C = np.corrcoef(A.T)
print("correction sd (top 20% rows) and correlation with the score:"); [print(f"  {k:24s} sd {D[k][reg].std():.4f} mean {D[k][reg].mean():+.4f} corr w/ stack {np.corrcoef(D[k][reg], st[reg])[0,1]:+.2f}  slope of refit on fold-mean {np.polyfit(base[k][reg], base[k][reg]+D[k][reg], 1)[0]:.3f}") for k in K]
print("correlations between corrections (rounded):"); print(pd.DataFrame(C, K, K).round(2).to_string())
np.savez(ROOT / "pool/deltas.npz", **{k.replace(":", "__"): v for k, v in D.items()})
