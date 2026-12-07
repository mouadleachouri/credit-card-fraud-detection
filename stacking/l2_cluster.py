"""Stack on correlation clusters of pool members (cluster mean of standardized members), nested outer CV.
Same member selection as stack_pool.py (gap 0.008, dedupe 0.99995, exclude glm10f and our mlpte)."""
import json, sys
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import ROOT, load
P = ROOT / "pool"
_, y, _ = load(); yv = y.values
info = json.load(open(P / "pool_names.json")); names = list(info)
ex = ("am:sameer_glm10f", "me:mlpte_s3")
keep = [i for i, n in enumerate(names) if not n.startswith(ex)]
best = max(info[names[i]] for i in keep)
keep = sorted([i for i in keep if info[names[i]] >= best - 0.008], key=lambda i: -info[names[i]])
O = np.load(P / "pool_oof.npy", mmap_mode="r")
X = np.asarray(O[:, keep]); C = np.corrcoef(X.T)
sel = []
for a in range(len(keep)):
    if all(C[a, b] < 0.99995 for b in sel): sel.append(a)
X, C = X[:, sel], C[np.ix_(sel, sel)]
X = (X - X.mean(0)) / X.std(0)
print("members", X.shape[1])
Z = linkage(squareform(1 - C, checks=False), "average")
for t in [float(a) for a in sys.argv[1].split(",")]:
    lab = fcluster(Z, t, "distance")
    K = lab.max()
    Xc = np.column_stack([X[:, lab == k].mean(1) for k in range(1, K + 1)])
    for Cr in [0.01, 0.1]:
        res = []
        for s in [7, 8, 9]:
            oof = np.zeros(len(yv))
            for a, v in StratifiedKFold(5, shuffle=True, random_state=s).split(Xc, yv):
                oof[v] = LogisticRegression(C=Cr, max_iter=3000).fit(Xc[a], yv[a]).decision_function(Xc[v])
            res.append(roc_auc_score(yv, oof))
        print(f"dist<{t}: {K} clusters, C={Cr}: {np.mean(res):.6f} {np.round(res, 6).tolist()}", flush=True)
