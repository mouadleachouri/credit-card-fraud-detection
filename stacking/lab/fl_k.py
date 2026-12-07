"""Value of K-fold + refit members next to the v8 set and the clean set. Usage: fl_k.py tag1,tag2,..."""
import sys, torch
from scipy.special import logit
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
lo = lambda o: std(logit((rankdata(o) - .5) / len(o))[:, None])
M = {t: lo(np.load(ROOT / f"preds/{t}.npz")["oof"]) for t in sys.argv[1].split(",")}
for nm, ex in (("v8 set", ("am:sameer_glm10f", "me:mlpte_s3", "dh:")), ("clean set", ("am:sameer_glm10f", "me:mlpte_s3", "dh:", "sd:v6", "am:sadam_v6"))):
    Xa, na, aa = members(ex=ex); X = torch.tensor(np.column_stack([Xa] + list(M.values())), device=dev); d = Xa.shape[1]; ks = list(M)
    def f(sel):
        c = torch.tensor(list(range(d)) + [d + i for i, q in enumerate(ks) if q in sel], device=dev)
        return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02))
    F = {"base": f([])}; F.update({q: f([q]) for q in ks})
    if len(ks) > 1: F["all"] = f(ks)
    print("##", nm, X.shape); r, o = nested(F, seeds=[7, 8], verbose=False)
    for k in F:
        if k != "base": print("  ", k, "diff %+.6f z=%.2f" % delong(avg(o["base"]), avg(o[k])))
    b = newton(X, Y, .02).cpu().numpy(); print("   weights:", {q: round(float(b[d + i]), 3) for i, q in enumerate(ks)}, "v6:", {n: round(float(b[i]), 3) for i, n in enumerate(na) if "v6_gb" in n}); del X; torch.cuda.empty_cache()
