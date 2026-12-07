"""New inputs for the stacker: OOF target encodings as columns, calibrated log-odds inputs, family means, raw LM LLRs."""
import numpy as np, torch
from fastlab import *
from common import folds, ROOT
Xn, names, auc = members()
X = torch.tensor(Xn, device=dev)
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
def ridge(C, Z=X, pen=None): return lambda a, v: pr(Z[v], newton(Z[a], Y[a], C, pen))
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
fam = np.array([n.split(":")[0] for n in names])
import fastlab; F = list(folds(fastlab._y))
def te(d):
    out = None
    for k, (a, v) in enumerate(F):
        z = np.load(ROOT / d / f"fold{k}.npz", allow_pickle=True)
        if out is None: out, cols = np.zeros((len(yv), z["v"].shape[1]), np.float32), list(z["cols"])
        out[v] = z["v"]
    isc = np.array([c.startswith("cnt_") for c in cols])
    return std(np.where(isc, out, lg(out)))
f = {"base": ridge(.02)}
E = np.column_stack([np.mean(Xn[:, fam == q], axis=1) for q in np.unique(fam) if (fam == q).sum() > 1])
f["fammean"] = ridge(.02, torch.cat([X, torch.tensor(std(E), device=dev)], 1))
# calibrated log-odds re-expression: per member, piecewise log-odds over 60 quantile bins (fit on outer-train only)
def calib(mix):
    nb = 60
    r = torch.zeros_like(X, dtype=torch.int16)
    for j in range(X.shape[1]):
        o = torch.argsort(X[:, j]); rk = torch.empty_like(o); rk[o] = torch.arange(len(o), device=dev)
        u = rk.double() / len(o)
        lo = -torch.log10(1 - u + 1e-6)                # finer bins in the fraud tail
        r[:, j] = torch.clamp((lo / 4.0 * nb).long(), 0, nb - 1).to(torch.int16)
    def h(a, v):
        Z = torch.empty((len(X), X.shape[1]), device=dev, dtype=torch.float32)
        base = Y[a].mean()
        for j in range(X.shape[1]):
            c = r[a, j].long()
            n = torch.bincount(c, minlength=nb).float(); k = torch.bincount(c, weights=Y[a], minlength=nb).float()
            p = (k + 5 * base) / (n + 5)
            lo = torch.log(p / (1 - p)); lo = torch.cummax(lo, 0)[0]
            Z[:, j] = lo[r[:, j].long()]
        Z = (Z - Z[a].mean(0)) / Z[a].std(0)
        if mix: Z = mix * Z + (1 - mix) * X
        return pr(Z[v], newton(Z[a], Y[a], .02))
    return h
nested(f)
for d in ("cache_te", "cache_digit", "cache_joint", "cache_pooled", "cache_cnt"):
    try: Z = te(d)
    except Exception as ex: print(d, "failed", ex); continue
    Zt = torch.cat([X, torch.tensor(Z, device=dev)], 1)
    print(d, Z.shape[1])
    for q in (3., 30.):
        pen = torch.cat([torch.ones(X.shape[1], device=dev), torch.full((Z.shape[1],), q, device=dev)])
        nested({"base": ridge(.02), f"{d}_{q}": ridge(.02, Zt, pen)}, verbose=False)
    del Zt; torch.cuda.empty_cache()
nested({"base": ridge(.02), "cal0.5": calib(.5)}, verbose=False)
