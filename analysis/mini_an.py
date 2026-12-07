"""Held-out world analysis: refit vs fold mean for every member, scaling of the 10-fold member's weight, oracle weights."""
import numpy as np, torch
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from fastlab import newton, yv, dev
import fl_d
from fl_d import delong
from common import ROOT
lo = lambda o: logit((rankdata(o) - .5) / len(o))
V = {}
def put(n, H, s): V.setdefault(n, np.zeros(len(yv)))[H] = rankdata(s)
W = []
for k in range(5):
    z = np.load(ROOT / f"preds/mini_{k}.npz"); I, H = z["I"], z["H"]; yt = torch.tensor(yv[I], device=dev, dtype=torch.float32)
    O = {q: lo(z["O_" + q]) for q in ("glmm_a", "glmm_b", "lgb", "V")}; T = {q[2:]: lo(z[q]) for q in z.files if q.startswith("T_")}
    def fit(ks):
        M = np.column_stack([O[q] for q in ks]); mu, sd = M.mean(0), M.std(0)
        return newton(torch.tensor((M - mu) / sd, device=dev, dtype=torch.float32), yt, .02)[:-1].cpu().numpy(), mu, sd
    sc = lambda ks, w, mu, sd: ((np.column_stack([T[q] for q in ks]) - mu) / sd) @ w
    A, B = ["glmm_a", "glmm_b", "lgb"], ["glmm_a", "glmm_b", "lgb", "V"]
    wa, wb = fit(A), fit(B); W.append(wb[0])
    put("A fold means", H, sc(A, *wa)); put("A, GLMM refits", H, sc(["a_refit", "b_refit", "lgb"], *wa)); put("A, all refits", H, sc(["a_refit", "b_refit", "lgb_refit"], *wa))
    put("A, mean of refit+fold mean", H, sc(A, *wa) + sc(["a_refit", "b_refit", "lgb"], *wa))
    put("B (V refit)", H, sc(B, *wb)); put("B, V fold mean", H, sc(["glmm_a", "glmm_b", "lgb", "V_fmean"], *wb)); put("B + GLMM refits", H, sc(["a_refit", "b_refit", "lgb", "V"], *wb))
    for c in (0.25, 0.5, 0.75, 1.25):
        w = wb[0].copy(); s0 = w.sum(); w[3] *= c; w[:2] *= (s0 - w[2] - w[3]) / w[:2].sum(); put(f"B, V weight x{c}", H, sc(B, w, *wb[1:]))
    put("A+B average", H, rankdata(sc(A, *wa)) + rankdata(sc(B, *wb)))
fl_d.yv = yv
for n in V: print("%-28s unseen AUC (mean of 5) %.6f  vs A: %+.6f z=%.2f | vs B: %+.6f z=%.2f" % ((n, np.mean([roc_auc_score(yv[H], V[n][H]) for H in [np.load(ROOT / f"preds/mini_{k}.npz")["H"] for k in range(5)]])) + delong(V["A fold means"], V[n]) + delong(V["B (V refit)"], V[n])))
print("mean B weights", np.mean(W, 0).round(2))
