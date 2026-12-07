"""Honest re-test: TE columns recomputed inside each outer-train (inner 5-fold OOF for train rows), strength prior from
outer-train AUC only, random-key null, paired DeLong z on the seed-averaged OOF scores."""
import numpy as np, torch, pandas as pd
from scipy.stats import rankdata
from fastlab import *
from common import DATA
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
def delong(s1, s2):
    """paired AUC difference (s2 - s1) and its z"""
    pos, neg = yv == 1, yv == 0; m, n = pos.sum(), neg.sum(); V10, V01, A = [], [], []
    for s in (s1, s2):
        r = rankdata(s); rp = rankdata(s[pos]); rn = rankdata(s[neg])
        v10 = (r[pos] - rp) / n; v01 = 1 - (r[neg] - rn) / m
        V10.append(v10); V01.append(v01); A.append(v10.mean())
    v = (V10[1] - V10[0]).var(ddof=1) / m + (V01[1] - V01[0]).var(ddof=1) / n
    return A[1] - A[0], (A[1] - A[0]) / np.sqrt(v)
avg = lambda L: np.mean([rankdata(o) for o in L], axis=0)
if __name__ == "__main__":
    # significance of things already decided (seed-7 nested OOFs on disk)
    L = lambda t: np.load(P / f"stack{t}_oof.npy")
    for a, b in (("_v4", "g_v4"), ("g_v4", "g_v9"), ("g_v9", "g_v8"), ("g_v4", "g_v8")):
        print("stack%s -> stack%s: diff %+.6f z=%.2f" % (a, b, *delong(L(a), L(b))))
    Xn, names, auc = members(gap=0.02)
    info_mu = None
    X = torch.tensor(Xn, device=dev); d = X.shape[1]
    raw = pd.read_csv(DATA / "train.csv", usecols=["time_of_day_hour", "day_of_week"])
    hd = torch.tensor(pd.factorize(raw.time_of_day_hour * 10 + raw.day_of_week)[0], device=dev)
    # residual evidence for hour x weekday at exact level
    s = L("g_v8"); p = 1 / (1 + np.exp(-s)); p *= yv.mean() / p.mean(); c = hd.cpu().numpy(); nb = c.max() + 1
    O, E, V = (np.bincount(c, weights=w, minlength=nb) for w in (yv, p, p * (1 - p)))
    print("hour x weekday cells", nb, "chi2 z = %.2f" % ((((O - E) ** 2 / V).sum() - nb) / np.sqrt(2 * nb)))
    rk = torch.empty_like(X)
    for j in range(d):
        o_ = torch.argsort(X[:, j]); rk[o_, j] = torch.arange(len(X), device=dev, dtype=torch.float32) / len(X)
    torch.cuda.empty_cache()
    def qual(a):
        ya = Y[a]; m = torch.zeros(len(X), device=dev); m[a] = 1; w1, w0 = m * Y, m * (1 - Y)
        return (w1 @ rk) / w1.sum() - (w0 @ rk) / w0.sum() + 0.5     # AUC from (near-)ranks inside outer-train
    def pen(a, al):
        q = qual(a); return torch.exp(al * ((q.max() - q) - (q.max() - q).mean()))
    def te(key, a, v, card, sm=20.):
        out = torch.empty(len(X), device=dev); g = torch.Generator(device=dev).manual_seed(0)
        f = torch.randint(0, 5, (len(a),), device=dev, generator=g); p0 = Y[a].mean()
        N = torch.bincount(key[a], minlength=card).float(); S = torch.bincount(key[a], weights=Y[a], minlength=card).float()
        for k in range(5):
            i = a[f == k]; n = N - torch.bincount(key[i], minlength=card); q = S - torch.bincount(key[i], weights=Y[i], minlength=card)
            out[i] = torch.logit(((q + sm * p0) / (n + sm))[key[i]])
        out[v] = torch.logit(((S + sm * p0) / (N + sm))[key[v]])
        return (out - out[a].mean()) / out[a].std()
    def model(al, keys=()):
        def h(a, v):
            pe = pen(a, al) if al else torch.ones(d, device=dev)
            if not keys: return pr(X[v], newton(X[a], Y[a], .02, pe))
            T = torch.stack([te(k, a, v, c) for k, c in keys], 1)
            return pr(torch.cat([X[v], T[v]], 1), newton(torch.cat([X[a], T[a]], 1), Y[a], .02, torch.cat([pe, torch.full((T.shape[1],), 1., device=dev)])))
        return h
    f = {"base": model(0), "g200": model(200), "g300": model(300), "g450": model(450), "g600": model(600), "hd": model(0, [(hd, nb)]), "g300hd": model(300, [(hd, nb)])}
    g = torch.Generator(device=dev).manual_seed(5)
    f.update({f"rnd{i}": model(0, [(torch.randint(0, nb, (len(X),), device=dev, generator=g), nb)]) for i in range(4)})
    r, o = nested(f, seeds=CONFIRM[:3], verbose=False)
    for k in f:
        if k != "base": print("%-8s diff %+.6f  DeLong z=%.2f" % (k, *delong(avg(o["base"]), avg(o[k]))))
