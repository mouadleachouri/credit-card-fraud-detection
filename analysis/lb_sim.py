"""Simulated leaderboard chasing on labeled rows. 300k random train rows play the test set: 60k public, 240k private.
Start = our honest nested stack; every probe perturbs it along a pool member (or a difference of two members) with a
random step and is kept only if the PUBLIC AUC rises. Then track what the PRIVATE AUC does."""
import numpy as np, torch
from fastlab import *
Xn, names, auc = members()
s0 = np.load(P / "stackg_v8_oof.npy"); s0 = torch.tensor((s0 - s0.mean()) / s0.std(), device="cpu", dtype=torch.float32)
X = torch.tensor(Xn)
def auc_t(y, s):
    o = torch.argsort(s); r = torch.empty_like(s, dtype=torch.float64); r[o] = torch.arange(1, len(s) + 1, dtype=torch.float64, device=s.device)
    n1 = y.sum().double(); n0 = len(y) - n1
    return float(((r * y).sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
CK = [100, 300, 1000, 3000]; res = []
for rep in range(6):
    g = np.random.default_rng(rep); ix = g.permutation(len(yv))[:300000]; pu, pr_ = ix[:60000], ix[60000:]
    yp, yr = torch.tensor(yv[pu], device=dev, dtype=torch.float32), torch.tensor(yv[pr_], device=dev, dtype=torch.float32)
    Xp, Xr = X[pu].to(dev), X[pr_].to(dev); sp, sr = s0[pu].to(dev), s0[pr_].to(dev)
    b0, p0 = auc_t(yp, sp), auc_t(yr, sr); best = b0; row = []; acc = 0
    for t in range(1, CK[-1] + 1):
        j = g.integers(X.shape[1]); a = float(g.choice([.02, .05, .1, .2]) * g.choice([-1, 1]))
        dp, dr = Xp[:, j], Xr[:, j]
        if g.random() < .6: k = g.integers(X.shape[1]); dp, dr = dp - Xp[:, k], dr - Xr[:, k]
        c = sp + a * dp; q = auc_t(yp, c)
        if q > best: best = q; sp = c; sr = sr + a * dr; acc += 1
        if t in CK: row.append((best - b0, auc_t(yr, sr) - p0))
    res.append(row); print(f"rep {rep}: start public {b0:.5f} private {p0:.5f} | " + " | ".join(f"{n} probes: public {a:+.5f} private {b:+.5f}" for n, (a, b) in zip(CK, row)) + f" ({acc} accepted)", flush=True)
R = np.array(res)
print("\nmean over reps:"); [print(f"  {n:5d} probes: public {R[:, i, 0].mean():+.5f}  private {R[:, i, 1].mean():+.5f}") for i, n in enumerate(CK)]
print("spread of the starting public score between random public sets: sd %.5f" % np.std([auc_t(torch.tensor(yv[q], device=dev, dtype=torch.float32), s0[q].to(dev)) for q in [np.random.default_rng(100 + i).permutation(len(yv))[:60000] for i in range(30)]]))
