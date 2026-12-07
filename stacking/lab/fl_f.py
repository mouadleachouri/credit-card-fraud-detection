"""Two fast new members on the 42-seed folds: AODE (class-conditional one-dependence counts) and kernel logistic
regression (random Fourier features, exact Newton). Then: do they help the g300 stack?"""
import itertools, time
import numpy as np, pandas as pd, torch, fastlab
from fastlab import *
from fl_d import delong, avg
from common import folds, load, NUM_COLS, BOOL_COLS, CAT_COLS
from scipy.special import logit
from scipy.stats import rankdata, norm
t0 = time.time()
A, _, it = load(); A = A.reset_index(drop=True); F = list(folds(fastlab._y)); ntr = len(yv)
cols = NUM_COLS + CAT_COLS + BOOL_COLS
def aode(nb_child, nb_par, sm):
    def enc(c, nb):
        u = A[c].nunique()
        return pd.factorize(A[c] if (c in CAT_COLS + BOOL_COLS or u <= nb) else pd.qcut(A[c].rank(method="first"), nb, labels=False))[0]
    ch = [torch.tensor(enc(c, nb_child)[:ntr], device=dev) for c in cols]; pa = [torch.tensor(enc(c, nb_par)[:ntr], device=dev) for c in cols]
    oof = np.zeros(ntr)
    for a, v in F:
        a, v = torch.tensor(a, device=dev), torch.tensor(v, device=dev); tot = []
        ya = Y[a].double()
        for i in range(len(cols)):
            kp = int(pa[i].max()) + 1
            P1 = torch.bincount(pa[i][a], weights=ya, minlength=kp); P0 = torch.bincount(pa[i][a], minlength=kp) - P1
            s = (torch.log(P1 + sm * P1.sum() / kp) - torch.log(P0 + sm * P0.sum() / kp))[pa[i][v]]
            for j in range(len(cols)):
                if i == j: continue
                kc = int(ch[j].max()) + 1; key = pa[i] * kc + ch[j]; n = kp * kc
                m1 = torch.bincount(ch[j][a], weights=ya, minlength=kc) + .5; m0 = torch.bincount(ch[j][a], minlength=kc) - m1 + 1
                m1, m0 = m1 / m1.sum(), m0 / m0.sum()
                c1 = torch.bincount(key[a], weights=ya, minlength=n); c0 = torch.bincount(key[a], minlength=n) - c1
                pk = torch.arange(n, device=dev) // kc; ck = torch.arange(n, device=dev) % kc
                l = torch.log((c1 + sm * m1[ck]) / (P1[pk] + sm)) - torch.log((c0 + sm * m0[ck]) / (P0[pk] + sm))
                s = s + l[key[v]]
            tot.append(s)
        oof[v.cpu().numpy()] = torch.stack(tot).mean(0).cpu().numpy()
    return oof
def rff(D, ls, C):
    Z = np.column_stack([norm.ppf((A[c].rank().values - .5) / len(A)) for c in NUM_COLS] + [(A[c] == u).values * 1.5 for c in CAT_COLS for u in A[c].unique()] + [A[c].values * 1.5 for c in BOOL_COLS])[:ntr]
    Z = torch.tensor(Z, device=dev, dtype=torch.float32); g = torch.Generator(device=dev).manual_seed(0)
    W = torch.randn(Z.shape[1], D, device=dev, generator=g) / ls; ph = torch.rand(D, device=dev, generator=g) * 6.2832
    Ph = torch.cat([torch.cat([Z[i:i + 50000], torch.cos(Z[i:i + 50000] @ W + ph)], 1).half() for i in range(0, ntr, 50000)]).float() if D <= 1000 else None
    pr = lambda z, b: z @ b[:-1].float() + b[-1].float(); oof = np.zeros(ntr)
    for a, v in F:
        b = newton(Ph[torch.tensor(a, device=dev)], Y[a], C); oof[v] = pr(Ph[torch.tensor(v, device=dev)], b).cpu().numpy()
    return oof
M = {}
for nb_c, nb_p, sm in ((50, 12, 30.), (200, 20, 100.), (20, 6, 10.)):
    k = f"aode{nb_c}_{nb_p}"; M[k] = aode(nb_c, nb_p, sm); print(k, round(roc_auc_score(yv, M[k]), 5), f"{time.time()-t0:.0f}s", flush=True)
for D, ls, C in ((700, 4., 1.), (700, 8., 1.)):
    k = f"rff{D}_{ls}"; M[k] = rff(D, ls, C); print(k, round(roc_auc_score(yv, M[k]), 5), f"{time.time()-t0:.0f}s", flush=True); torch.cuda.empty_cache()
np.savez(P / "fast_members.npz", **M)
Xn, names, auc = members(); d = Xn.shape[1]; g = torch.tensor(auc.max() - auc, device=dev); pe = torch.exp(300 * (g - g.mean()))
N = {k: std(logit((rankdata(o) - .5) / ntr)[:, None]) for k, o in M.items()}
X = torch.tensor(np.column_stack([Xn] + list(N.values())), device=dev); ix = {k: d + i for i, k in enumerate(N)}
pr = lambda z, b: z @ b[:-1].float() + b[-1].float()
def fit(ks):
    c = torch.tensor(list(range(d)) + [ix[k] for k in ks], device=dev); q = torch.cat([pe, torch.ones(len(ks), device=dev, dtype=torch.float64)])
    if not ks: return lambda a, v: pr(X[v, :d], newton(X[a, :d] , Y[a], .02, pe))
    def h(a, v):
        b = newton(X[a][:, c], Y[a], .02, q); return pr(X[v][:, c], b)
    return h
f = {"g300": fit([])}; f["aode"] = fit([k for k in N if k[0] == "a"]); f["rff"] = fit([k for k in N if k[0] == "r"])
r, o = nested(f, seeds=[7, 8], verbose=False)
for k in ("aode", "rff"): print(k, "diff %+.6f z=%.2f" % delong(avg(o["g300"]), avg(o[k])))
