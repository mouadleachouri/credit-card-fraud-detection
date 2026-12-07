import numpy as np, torch
from scipy.stats import rankdata
from fastlab import members, yv, P, newton, Y, dev
Xn, names, auc, Xt = members(test=True)
X = torch.tensor(Xn, device=dev); b = newton(X, Y, .02).cpu().numpy(); w = b[:-1]; del X; torch.cuda.empty_cache()
so, st = Xn @ w + b[-1], Xt @ w + b[-1]
h = lambda s: (lambda p: p * (1 - p))(1 / (1 + np.exp(-s)))
def cov(X, q):
    q = (q / q.sum()).astype(np.float32); m = (X * q[:, None]).sum(0); Z = (X - m) * np.sqrt(q)[:, None]; return (Z.T @ Z).astype(np.float64)
So, St = cov(Xn, h(so)), cov(Xt, h(st))
ev, U = np.linalg.eigh(So); o = np.argsort(-ev); ev, U = ev[o], U[:, o]; tv = np.einsum("ij,jk,ki->i", U.T, St, U); c = U.T @ w
print("share of score variance from all disagreement directions (1..380): OOF %.4f  test %.4f" % ((c[1:] ** 2 * ev[1:]).sum(), (c[1:] ** 2 * tv[1:]).sum()))
bad = tv > 1.5 * ev; print("directions with test var > 1.5x OOF:", bad.sum(), "| their contribution to score variance: OOF %.5f test %.5f" % ((c[bad] ** 2 * ev[bad]).sum(), (c[bad] ** 2 * tv[bad]).sum()))
# near twins out-of-fold that differ on test (whole-population correlation)
D = lambda M: np.corrcoef(M.T.astype(np.float64))
Co, Ct = D(Xn), D(Xt); iu = np.triu_indices(len(w), 1); do, dt = 1 - Co[iu], 1 - Ct[iu]
k = np.argsort(-(dt / do))[:22]
print("pairs: (1-corr) OOF -> test, ratio, weights")
for q in k:
    i, j = iu[0][q], iu[1][q]; print(f"  {names[i][:38]:38s} {names[j][:38]:38s} {do[q]:.5f} -> {dt[q]:.5f}  x{dt[q]/do[q]:5.1f}  w {w[i]:+.2f} {w[j]:+.2f}")
# members whose test ranking disagrees with everyone more than their OOF does
rep = Co.copy(); R = []
for i in range(len(w)):
    nn = np.argsort(-Co[i])[1:6]; R.append(((1 - Ct[i, nn]).mean() / (1 - Co[i, nn]).mean(), names[i], w[i], (1 - Co[i, nn]).mean(), (1 - Ct[i, nn]).mean()))
R.sort(reverse=True); print("members whose distance to their 5 nearest OOF neighbours grows most on test:"); [print(f"  x{r:.1f}  {n}  w={q:+.2f}  1-corr {a:.5f} -> {t:.5f}") for r, n, q, a, t in R[:14]]
