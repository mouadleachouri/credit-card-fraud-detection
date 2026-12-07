import torch
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa = members(ex=("me:mlpte_s3", "dh:", "am:megayak_shallow_tree"))
E, F_ = np.load(P / "extra_block.npz"), np.load(P / "extra_xf.npz"); en = list(E["names"]) + list(F_["names"]); EO = np.column_stack([E["oof"], F_["oof"]])
ea = np.array([roc_auc_score(yv, EO[:, i]) for i in range(len(en))]); names = na + en; auc = np.r_[aa, ea]
X = torch.tensor(np.column_stack([Xa, std(EO)]), device=dev); pe = torch.exp(300 * (torch.tensor(auc.max() - auc, device=dev) - 0.00254))
base = [i for i, n in enumerate(names) if n in na and n != "am:sameer_glm10f"]; ix = lambda *p: [i for i, n in enumerate(names) if n.startswith(p)]
g10 = ix("am:sameer_glm10f", "sd:v6_glm10")
def f(c): c = torch.tensor(sorted(set(c)), device=dev); return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02, pe[c]))
F = {"base": f(base), "+g10": f(base + g10), "+xf": f(base + ix("xf:")), "+g10+xf": f(base + g10 + ix("xf:")), "+xf token": f(base + g10 + ix("xf:11", "xf:08")), "+g10 no v6": f([i for i in base if "v6_gb" not in names[i]] + g10)}
r, o = nested(F, seeds=SEARCH[:2], verbose=False)
for k in F:
    if k != "base": print(k, "diff %+.6f z=%.2f" % delong(avg(o["base"]), avg(o[k])))
