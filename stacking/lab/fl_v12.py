"""Extras (many-fold etc.), EB family penalties, on confirm seeds not used for picking them. Base = v8 + s4047 + prior."""
import torch
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa = members(ex=("me:mlpte_s3x",), gap=0.02)          # everything in the pool incl. glm10f, mlpte, dh
E = np.load(P / "extra_block.npz"); en = list(E["names"]); ea = np.array([roc_auc_score(yv, E["oof"][:, i]) for i in range(len(en))])
names = na + en; auc = np.r_[aa, ea]; X = torch.tensor(np.column_stack([Xa, std(E["oof"])]), device=dev)
g = torch.tensor(auc.max() - auc, device=dev); pe = torch.exp(300 * (g - 0.00254))
B = lambda n: not n.startswith(("am:sameer_glm10f", "me:mlpte_s3", "dh:", "am:megayak_shallow_tree")) and n in na and auc[names.index(n)] >= aa.max() - .008
base = [i for i, n in enumerate(names) if B(n)]; ix = lambda *p: [i for i, n in enumerate(names) if n.startswith(p)]
def f(c, p=pe, C=.02):
    c = torch.tensor(sorted(set(c)), device=dev); return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], C, p[c]))
tf = ix("sd:v6_glm10", "ss:10f_", "am:sameer_glm10f")
F = {"base": f(base), "+glm10s": f(base + ix("sd:v6_glm10", "am:sameer_glm10f")), "+ss10f": f(base + ix("ss:10f_")), "+all10f": f(base + tf), "+tfm": f(base + ix("tfm:")), "+dh": f(base + ix("dh:")), "+mlpte": f(base + ix("me:mlpte")), "+glmmK": f(base + ix("me:glmmK")),
     "gap.02": f([i for i, n in enumerate(names) if n in na and not n.startswith(("am:sameer_glm10f", "me:mlpte_s3", "dh:", "am:megayak_shallow"))]), "+all": f(list(range(len(names))))}
print(len(base), len(names)); r, o = nested(F, seeds=SEARCH[:2], verbose=False)
for k in F:
    if k != "base": print(k, "diff %+.6f z=%.2f" % delong(avg(o["base"]), avg(o[k])))
# empirical Bayes: one variance per family (MacKay), fitted inside each outer-train
fam = np.array([n.split(":")[0] for n in names]); 
def eb(c, it=4, key=fam, C0=.02):
    c = np.array(sorted(set(c))); ct = torch.tensor(c, device=dev); kk = key[c]; u = sorted(set(kk))
    def h(a, v):
        Xc, ya = X[a][:, ct], Y[a]; lam = torch.full((len(c),), 1 / C0, device=dev, dtype=torch.float64) * pe[ct]
        for _ in range(it):
            b = newton(Xc, ya, 1., lam, tol=1e-6); p = torch.sigmoid(pr(Xc, b)); hh = (p * (1 - p))
            H = torch.zeros(len(c), len(c), device=dev, dtype=torch.float64)
            for i in range(0, len(ya), 100000): H += ((Xc[i:i+100000] * hh[i:i+100000, None]).T @ Xc[i:i+100000]).double()
            V = torch.linalg.inv(H + torch.diag(lam)).diagonal(); gm = 1 - lam * V; new = lam.clone()
            for q in u:
                m = torch.tensor(kk == q, device=dev); w2 = (b[:-1][m] ** 2 * pe[ct][m]).sum(); new[m] = (gm[m].sum() / w2.clamp_min(1e-8)).clamp(5, 5000) * pe[ct][m]
            lam = torch.exp(.5 * torch.log(lam) + .5 * torch.log(new))
        return pr(X[v][:, ct], newton(Xc, ya, 1., lam))
    return h
one = np.array(["x"] * len(names))
F = {"base": f(base), "EB global": eb(base, key=one), "EB family": eb(base)}
r, o = nested(F, seeds=SEARCH[:2], verbose=False)
for k in F:
    if k != "base": print(k, "diff %+.6f z=%.2f" % delong(avg(o["base"]), avg(o[k])))
