import torch
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa = members(); X = torch.tensor(Xa, device=dev); d = X.shape[1]; print(d)
g = torch.tensor(aa.max() - aa, device=dev); pe = torch.exp(300 * (g - g.mean()))
new = [i for i, n in enumerate(na) if "s4047" in n]; old = torch.tensor([i for i in range(d) if i not in new], device=dev)
F = {"v8": lambda a, v: pr(X[v][:, old], newton(X[a][:, old], Y[a], .02)), "+s4047": lambda a, v: pr(X[v], newton(X[a], Y[a], .02)), "+s4047+prior": lambda a, v: pr(X[v], newton(X[a], Y[a], .02, pe))}
r, o = nested(F, seeds=CONFIRM[:3], verbose=False)
for k in F:
    if k != "v8": print(k, "diff %+.6f z=%.2f" % delong(avg(o["v8"]), avg(o[k])))
