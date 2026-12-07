"""Family ablation on the v8 member set: what does the nested stack lose when a family is removed?"""
import torch
from fastlab import *
Xn, names, auc = members()
X = torch.tensor(Xn, device=dev)
fam = np.array([n.split(":")[0] for n in names])
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
def sub(mask):
    c = torch.tensor(np.where(mask)[0], device=dev)
    def h(a, v):
        return pr(X[v][:, c], newton(X[a][:, c], Y[a], .02))
    return h
b = newton(X, Y, .02)[:-1].cpu().numpy()
print("family: n, best AUC, sum|w|, sum w")
for q in sorted(set(fam), key=lambda q: -np.abs(b[fam == q]).sum()):
    print(f"  {q:4s} n={(fam == q).sum():3d} best={auc[fam == q].max():.5f} sum|w|={np.abs(b[fam == q]).sum():.3f} sum w={b[fam == q].sum():+.3f}")
f = {"all": sub(np.ones(len(fam), bool))}
for q in sorted(set(fam)):
    f["-" + q] = sub(fam != q)
lm = fam == "lm"
f["onlyLM"] = sub(lm)
f["onlyLM+sd"] = sub(lm | (fam == "sd"))
nested(f, seeds=[7], verbose=False)
print([(n, round(a, 5), round(float(w), 3)) for n, a, w in zip(names, auc, b) if n.split(":")[0] in ("lm", "sd", "my", "wn")])
