"""Mixed model with K-fold OOF (other split than the pool's) + full refit for the test set.
Usage: python glmm_kfold.py <tag> <K> <split seed> <json cfg>. Saves preds/glmmK_<tag>.npz (oof, test refit, test fold-mean)."""
import json, sys, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import glmm
from common import ROOT, load
dev = "cuda"
tag, K, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); cf = dict(glmm.cfg, **(json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}))
_, y, _ = load(); yv = y.values; n, nt = len(yv), 299984
codes, sizes, names = glmm.load_codes(cf["drop"], test=True); Y = torch.tensor(np.r_[yv, np.zeros(nt)], device=dev, dtype=torch.float32)
oof, tm, t0 = np.zeros(n), np.zeros(nt), time.time()
def fit(a): return glmm.fit(codes, sizes, Y, torch.tensor(a, device=dev), None, cf, None)[0].cpu().numpy()
for k, (a, v) in enumerate(StratifiedKFold(K, shuffle=True, random_state=seed).split(np.zeros(n), yv)):
    z = fit(a); oof[v] = z[v]; tm += z[n:] / K
    if k % 5 == 0: print(f"  fold {k}: {roc_auc_score(yv[v], z[v]):.5f} {time.time()-t0:.0f}s", flush=True)
z = fit(np.arange(n)); print(tag, "OOF AUC %.6f" % roc_auc_score(yv, oof), "corr refit vs fold-mean on test %.5f" % np.corrcoef(z[n:], tm)[0, 1], f"{time.time()-t0:.0f}s")
np.savez(ROOT / f"preds/glmmK_{tag}.npz", oof=oof, refit=z[n:], fmean=tm)
