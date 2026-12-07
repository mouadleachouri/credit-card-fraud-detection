import torch, time
from fastlab import *
Xn, names, auc = members()
X = torch.tensor(Xn, device=dev)
d = X.shape[1]
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
fam = np.array([n.split(":")[0] for n in names])
aucT = torch.tensor(auc, device=dev)
def ridge(C, pen=None, Z=X):
    return lambda a, v: pr(Z[v], newton(Z[a], Y[a], C, pen))
gap = (aucT.max() - aucT)
f = {"base": ridge(.02), "C.012": ridge(.012)}
# penalties by member strength / family size / LM favoured
for al in (100, 300): f[f"gap{al}"] = ridge(.02, torch.exp(al * (gap - gap.mean())))
fs = torch.tensor([float((fam == q).sum()) for q in fam], device=dev)
f["famsize"] = ridge(.02, (fs / fs.mean()) ** 0.5)
lm = torch.tensor([q == "lm" for q in fam], device=dev)
for k in (0.1, 0.3): f[f"lm{k}"] = ridge(.02, torch.where(lm, k, 1.0))
# spectral prior: penalty in the eigenbasis ~ ev^-alpha (trust high-variance directions more / less)
ev, U = torch.linalg.eigh((X.T @ X).double() / len(X))
ev = ev.clamp_min(1e-5)
Zp = X @ U.float()
for al in (-.25, .25, .5):
    q = ev ** (-al); q = q / torch.exp(torch.log(q).mean())
    for C in (.02, .06): f[f"sp{al}_{C}"] = ridge(C, q, Zp)
nested(f)
# two-step adaptive ridge (prior scale from a first fit)
def adapt(g, C):
    def h(a, v):
        b = newton(X[a], Y[a], .02)
        w = b[:-1].abs(); pen = 1 / (w / w.mean() + g); pen = pen / pen.mean()
        return pr(X[v], newton(X[a], Y[a], C, pen))
    return h
nested({"base": ridge(.02), **{f"ad{g}_{C}": adapt(g, C) for g in (.3, 1) for C in (.02, .01)}})
