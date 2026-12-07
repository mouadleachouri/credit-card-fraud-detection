import numpy as np, torch, fastlab
from fastlab import *
from common import folds, ROOT
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
F = list(folds(fastlab._y))
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
J = None
for k, (a, v) in enumerate(F):
    z = np.load(ROOT / "cache_joint" / f"fold{k}.npz", allow_pickle=True)
    if J is None: J, cols = np.zeros((len(yv), z["v"].shape[1]), np.float32), list(z["cols"])
    J[v] = z["v"]
print(cols)
isc = np.array([c.startswith("cnt_") for c in cols])
JZ = std(np.where(isc, J, lg(J)))
# negative control: OOF TE (m=100) of random keys with varied cardinality
rng = np.random.default_rng(1); R = []
for card in (100, 300, 1000, 3000, 10000, 30000, 100000, 100, 300, 1000, 3000, 10000, 30000):
    key = rng.integers(0, card, len(yv)); o = np.zeros(len(yv))
    for a, v in F:
        n = np.bincount(key[a], minlength=card); s = np.bincount(key[a], weights=yv[a], minlength=card); p0 = yv[a].mean()
        o[v] = ((s + 100 * p0) / (n + 100))[key[v]]
    R.append(lg(o))
RZ = std(np.column_stack(R))
for gp in (0.008, 0.02):
    Xn, names, auc = members(gap=gp)
    X = torch.tensor(Xn, device=dev); aucT = torch.tensor(auc, device=dev); g = aucT.max() - aucT
    pen = lambda al: torch.exp(al * (g - 0.00254))
    def ridge(C, Z, p): return lambda a, v: pr(Z[v], newton(Z[a], Y[a], C, p))
    f = {"base": ridge(.02, X, None if gp == .008 else pen(0))}
    for al in (300, 600, 1000):
        for C in (.02, .04): f[f"g{al}_{C}"] = ridge(C, X, pen(al))
    print("gap", gp, X.shape); nested(f, verbose=False)
    if gp == .008:
        XJ = torch.cat([X, torch.tensor(JZ, device=dev)], 1); XR = torch.cat([X, torch.tensor(RZ, device=dev)], 1)
        o = torch.ones(13, device=dev, dtype=torch.float64)
        nested({"base": f["base"], "joint": ridge(.02, XJ, torch.cat([pen(0), o * 10])),
                "joint+g300": ridge(.02, XJ, torch.cat([pen(300), o * 10])), "joint+g600": ridge(.02, XJ, torch.cat([pen(600), o * 10])),
                "randctl": ridge(.02, XR, torch.cat([pen(0), o * 10]))}, verbose=False)
        for nm, j in zip(cols, range(13)):
            idx = list(range(X.shape[1])) + [X.shape[1] + j]
            Z1 = XJ[:, idx]
            print(nm, end=" "); r, _ = nested({"base": f["base"], "one": ridge(.02, Z1, None)}, seeds=[7], verbose=False)
            del Z1
        del XJ, XR
    del X, f; torch.cuda.empty_cache()
