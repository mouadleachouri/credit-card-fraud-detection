import torch
from scipy.special import logit
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
lo = lambda o: std(logit((rankdata(o) - .5) / len(o))[:, None])
z = np.load(P / "orig_models.npz"); M = {k[:-4]: lo(z[k]) for k in z.files if k.endswith("_oof")}
Xa, na, aa = members(); X = torch.tensor(np.column_stack([Xa] + list(M.values())), device=dev); d = Xa.shape[1]; ks = list(M)
def f(sel):
    c = torch.tensor(list(range(d)) + [d + i for i, q in enumerate(ks) if q in sel], device=dev)
    return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02))
F = {"base": f([])}; F.update({q: f([q]) for q in ks}); F["all"] = f(ks)
r, o = nested(F, seeds=[7, 8], verbose=False)
for k in F:
    if k != "base": print(k, "diff %+.6f z=%.2f" % delong(avg(o["base"]), avg(o[k])))
b = newton(X, Y, .02); print("full-data weights of the original-only models:", {q: round(float(b[d + i]), 3) for i, q in enumerate(ks)})
