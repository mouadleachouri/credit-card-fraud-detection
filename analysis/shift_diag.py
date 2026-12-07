"""How do the members' covariances differ between OOF (single fold model) and test (fold averages / refits)?"""
import numpy as np
from fastlab import members, yv, P
Xn, names, auc, Xt = members(test=True)
so = np.load(P / "stackg_v8_oof.npy"); st = np.load(P / "stackg_v8_test.npy")
h = lambda s: (lambda p: p * (1 - p))(1 / (1 + np.exp(-s)))
print("mean predicted fraud rate: OOF %.5f  test %.5f  (true train rate %.5f)" % ((1 / (1 + np.exp(-so))).mean(), (1 / (1 + np.exp(-st))).mean(), yv.mean()))
for q in (.5, .9, .99, .999): print(f"  score quantile {q}: OOF {np.quantile(so, q):+.3f} test {np.quantile(st, q):+.3f}")
def cov(X, w):
    w = w / w.sum(); m = (X * w[:, None]).sum(0); Z = (X - m) * np.sqrt(w)[:, None].astype(np.float32); return Z.T @ Z
So, St = cov(Xn, h(so).astype(np.float32)), cov(Xt, h(st).astype(np.float32))
ev, U = np.linalg.eigh(So); o = np.argsort(-ev); ev, U = ev[o], U[:, o]; r = np.einsum("ij,jk,ki->i", U.T, St, U) / ev
for a, b in ((0, 1), (1, 5), (5, 15), (15, 40), (40, 80), (80, 150), (150, 250), (250, 381)):
    print(f"directions {a:3d}-{b:3d}: OOF variance {ev[a:b].mean():.2e}  test/OOF variance ratio mean {r[a:b].mean():.3f} (min {r[a:b].min():.3f} max {r[a:b].max():.3f})")
fam = np.array([n.split(":")[0] for n in names])
ds, do = np.sqrt(np.diag(St)), np.sqrt(np.diag(So))
Ct, Co = St / np.outer(ds, ds), So / np.outer(do, do)
for f in ("lm", "gp", "bp", "ss", "me", "ac", "sd"):
    i = np.where(fam == f)[0]; iu = np.triu_indices(len(i), 1); print(f"family {f}: mean within-family 1-corr OOF {1-Co[np.ix_(i,i)][iu].mean():.4f} test {1-Ct[np.ix_(i,i)][iu].mean():.4f}")
