"""Value of the new k10 members next to v12 (search seeds). argv: npz:key pairs already on disk"""
import sys, torch
from scipy.special import logit
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
lo = lambda o: std(logit((rankdata(o) - .5) / len(o))[:, None])
Xa, na, aa = members(ex=("me:mlpte_s3", "dh:", "am:megayak_shallow_tree"))
E = np.load(P / "extra_block.npz"); e = E["oof"][:, list(E["names"]).index("sd:v6_glm10")]
M = {}
for s in sys.argv[1].split(","):
    n, f = s.split("="); q = np.load(ROOT / f); M[n] = q["oof"] if f.endswith("npz") else q
auc = np.r_[aa, roc_auc_score(yv, e), [roc_auc_score(yv, o) for o in M.values()]]; names = na + ["sd:v6_glm10"] + list(M); print({k: round(float(a), 6) for k, a in zip(M, auc[-len(M):])})
X = torch.tensor(np.column_stack([Xa, std(e[:, None])] + [lo(o) for o in M.values()]), device=dev); d = X.shape[1] - len(M); pe = torch.exp(300 * (torch.tensor(np.maximum(aa.max(), auc.max()) - auc, device=dev) - .00254))
def f(c): c = torch.tensor(c, device=dev); return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02, pe[c]))
F = {"v12": f(list(range(d)))}; F.update({n: f(list(range(d)) + [d + i]) for i, n in enumerate(M)}); F["all"] = f(list(range(d + len(M))))
r, o = nested(F, seeds=SEARCH[:2], verbose=False)
for k in F:
    if k != "v12": print(k, "diff %+.6f z=%.2f" % delong(avg(o["v12"]), avg(o[k])))
b = newton(X, Y, .02, pe).cpu().numpy(); print("weights", {n: round(float(b[d + i]), 3) for i, n in enumerate(M)})
