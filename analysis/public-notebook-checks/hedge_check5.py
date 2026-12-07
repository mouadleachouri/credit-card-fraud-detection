"""Do areebbb's out-of-fold columns add to our nested stack? (v8 set and clean set), DeLong on seed-averaged nested OOFs.
Run isolated: python -I hedge_check5.py <lib dir>"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, torch
from scipy.special import logit
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
lo = lambda o: std(logit((rankdata(o) - .5) / len(o))[:, None])
D = ROOT / "external/k_areebbb_small-rank-shift_nov29"
o = pd.read_csv(D / "n30_oof.csv"); s = pd.read_csv(D / "n29_support_oof.csv")
E = {"xgb_oof": o.xgb_oof.values, "lm_oof": o.lm_oof.values, "calibrated_oof": o.calibrated_oof.values, "support": -s.support_distance.values}
M = {k: lo(v) for k, v in E.items()}
print("singles:", {k: round(roc_auc_score(yv, v[:, 0]), 5) for k, v in M.items()})
for nm, ex in (("v8 set", ("am:sameer_glm10f", "me:mlpte_s3", "dh:")), ("clean set", ("am:sameer_glm10f", "me:mlpte_s3", "dh:", "sd:v6", "am:sadam_v6"))):
    Xa, na, aa = members(ex=ex); X = torch.tensor(np.column_stack([Xa] + list(M.values())), device=dev); d = Xa.shape[1]; ks = list(M)
    def f(sel):
        c = torch.tensor(list(range(d)) + [d + i for i, q in enumerate(ks) if q in sel], device=dev)
        return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02))
    F = {"base": f([])}; F.update({q: f([q]) for q in ks}); F["xgb+lm"] = f(["xgb_oof", "lm_oof"]); F["all4"] = f(ks)
    print("##", nm, X.shape); r, oo = nested(F, seeds=[7, 8], verbose=False)
    for k in F:
        if k != "base": print("  ", k, "diff %+.6f z=%.2f" % delong(avg(oo["base"]), avg(oo[k])))
    b = newton(X, Y, .02).cpu().numpy(); print("   full-data weights:", {q: round(float(b[d + i]), 3) for i, q in enumerate(ks)}); del X; torch.cuda.empty_cache()
