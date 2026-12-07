"""(1) stack without the mismatched 10-fold members; (2) ranks normalised inside each fold instead of globally."""
import json, torch
from scipy.special import logit
from fastlab import *
from fl_d import delong, avg
from common import folds
import fastlab
BAD = ("sd:v6", "am:sadam_v6")
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa = members()
print("10-fold members inside the v8 set:", [n for n in na if n.startswith(BAD)])
Xc, nc, ac = members(ex=("am:sameer_glm10f", "me:mlpte_s3", "dh:") + BAD)
print("v8 set", Xa.shape[1], "-> clean set", Xc.shape[1], "best clean", round(ac.max(), 6))
fo = np.zeros(len(yv), int)
for k, (a, v) in enumerate(folds(fastlab._y)): fo[v] = k
def within(X):
    Z = np.empty_like(X); T = torch.tensor(X, device=dev)
    for k in range(5):
        i = torch.tensor(np.where(fo == k)[0], device=dev); m = len(i)
        for s in range(0, X.shape[1], 64):
            q = T[i][:, s:s + 64]; r = torch.argsort(torch.argsort(q, 0), 0).double()
            Z[fo == k, s:s + 64] = torch.logit((r + .5) / m).float().cpu().numpy()
    return (Z - Z.mean(0)) / Z.std(0)
Za = within(Xa); torch.cuda.empty_cache()
Zc = within(Xc); torch.cuda.empty_cache()
out = {}
for nm, M in (("v8 set, global rank", Xa), ("v8 set, rank in fold", Za), ("clean, global rank", Xc), ("clean, rank in fold", Zc)):
    X = torch.tensor(M, device=dev)
    r, o = nested({"b": lambda a, v: pr(X[v], newton(X[a], Y[a], .02))}, seeds=[7, 8], verbose=False)
    fa = np.mean([[roc_auc_score(yv[fo == k], q[fo == k]) for k in range(5)] for q in o["b"]])
    out[nm] = avg(o["b"]); print(f"{nm:24s} nested AUC {np.mean(r['b']):.6f}   mean of within-fold AUCs {fa:.6f}", flush=True)
    del X; torch.cuda.empty_cache()
B = out["v8 set, global rank"]
for k in out: print(k, "vs v8: diff %+.6f z=%.2f" % delong(B, out[k])) if k != "v8 set, global rank" else None
np.save(P / "Zc_rankinfold.npy", Zc); json.dump(nc, open(P / "Zc_names.json", "w"))
