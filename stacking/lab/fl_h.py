"""Does the mixed model add to the stack? (with / without 10-fold members), DeLong on seed-averaged nested OOFs."""
import torch, sys, glob
from scipy.special import logit
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
lo = lambda o: std(logit((rankdata(o) - .5) / len(o))[:, None])
M = {q: lo(np.load(ROOT / f"preds/glmm_{q}_oof.npy")) for q in sys.argv[1].split(",")}
Xa, na, aa = members()
print({q: round(roc_auc_score(yv, v[:, 0]), 5) for q, v in M.items()}, "corr with best members", {q: round(float(np.corrcoef(v[:, 0], Xa[:, 0])[0, 1]), 4) for q, v in M.items()})
X = torch.tensor(np.column_stack([Xa] + [M[q] for q in M]), device=dev); d = Xa.shape[1]
def f(ks):
    c = torch.tensor(list(range(d)) + [d + i for i, q in enumerate(M) if q in ks], device=dev)
    return (lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02)))
F = {"base": f([])}; F.update({q: f([q]) for q in M}); F["all"] = f(list(M))
r, o = nested(F, seeds=[7, 8], verbose=False)
for k in F:
    if k != "base": print(k, "diff %+.6f z=%.2f" % delong(avg(o["base"]), avg(o[k])))
