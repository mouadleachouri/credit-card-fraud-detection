import numpy as np, torch
from fastlab import *
from fl_d import delong, avg
from common import load as _l, BOOL_COLS, CAT_COLS, NUM_COLS
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xn, names, auc = members(); X = torch.tensor(Xn, device=dev); d = X.shape[1]
g = torch.tensor(auc.max() - auc, device=dev); pe = torch.exp(300 * (g - g.mean()))
fam = np.array([n.split(":")[0] for n in names])
cache = {}
def base(a, v, C=.02, p=None):
    return newton(X[a], Y[a], C, p)
def robust(kind, q):
    def h(a, v):
        Xa, ya = X[a], Y[a]; b = newton(Xa, ya, .02, pe).float().clone().requires_grad_(True); n = len(a); pf = pe.float()
        opt = torch.optim.LBFGS([b], lr=1, max_iter=40, history_size=15, line_search_fn="strong_wolfe", tolerance_grad=1e-8)
        def c():
            opt.zero_grad(); z = Xa @ b[:-1] + b[-1]
            if kind == "cap": p = (1 - q) * torch.sigmoid(z); l = -(ya * (torch.nn.functional.logsigmoid(z)) + (1 - ya) * torch.log1p(-p))
            elif kind == "floor": p = q + (1 - q) * torch.sigmoid(z); l = -(ya * torch.log(p) + (1 - ya) * torch.log1p(-p.clamp(max=1 - 1e-6)))
            elif kind == "focal": s = torch.sigmoid(z); l = torch.nn.functional.binary_cross_entropy_with_logits(z, ya, reduction="none") * torch.where(ya == 1, 1 - s, s).clamp_min(1e-6) ** q
            elif kind == "clog": l = torch.where(ya == 1, -torch.log(-torch.expm1(-torch.exp(z.clamp(-20, 4))) + 1e-12), torch.exp(z.clamp(-20, 4)))
            L = (.02 * l.sum() + .5 * (pf * b[:-1] ** 2).sum()) / n; L.backward(); return L
        opt.step(c); return pr(X[v], b.detach())
    return h
def bag(nb, frac, C, p):
    def h(a, v):
        Xa, Xv, ya = X[a], X[v], Y[a]; G = torch.Generator().manual_seed(int(v[0])); s = 0
        for _ in range(nb):
            c = torch.randperm(d, generator=G)[:int(frac * d)].to(dev)
            s = s + pr(Xv[:, c], newton(Xa[:, c], ya, C, None if p is None else p[c], tol=1e-6))
        return s / nb
    return h
R, _, it = _l(); R = R[it].reset_index(drop=True)
Fm = std(np.column_stack([Xn[:, fam == q].mean(1) for q in ("lm", "gp", "bp", "me", "ac", "mp", "sd", "ss")]))
Q = std(np.column_stack([R[c].rank().values for c in NUM_COLS] + [R[c].values for c in BOOL_COLS] + [(R[c] == u).values for c in CAT_COLS for u in R[c].unique()]))
I = torch.tensor(std(np.column_stack([Fm[:, i] * Q[:, j] for i in range(8) for j in range(Q.shape[1])])), device=dev)
def seg(q):
    def h(a, v):
        b = newton(X[a], Y[a], .02, pe); za = pr(X[a], b)
        e = newton(I[a], Y[a], .02, torch.full((I.shape[1],), q, device=dev), off=za)
        return pr(X[v], b) + pr(I[v], e)
    return h
f = {"g300": lambda a, v: pr(X[v], base(a, v, .02, pe)), "cap.1": robust("cap", .1), "cap.3": robust("cap", .3), "floor1e-4": robust("floor", 1e-4), "floor1e-3": robust("floor", 1e-3),
     "focal.5": robust("focal", .5), "focal1": robust("focal", 1.), "cloglog": robust("clog", 0), "seg10": seg(10.), "seg100": seg(100.)}
r, o = nested(f, seeds=[7, 8])
for k in f:
    if k != "g300": print("%-9s diff %+.6f z=%.2f" % (k, *delong(avg(o["g300"]), avg(o[k]))))
del I; torch.cuda.empty_cache()
f = {"g300": f["g300"], "bag20_.5": bag(20, .5, .02, pe), "bag20_.5C4": bag(20, .5, .04, pe), "bag20_.25": bag(20, .25, .03, pe)}
r, o = nested(f, seeds=[7, 8])
for k in f:
    if k != "g300": print("%-9s diff %+.6f z=%.2f" % (k, *delong(avg(o["g300"]), avg(o[k]))))
