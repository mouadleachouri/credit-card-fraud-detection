"""How far should one move along (refit - fold mean)? And does the correction of one model family help another?"""
import numpy as np, torch
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from fastlab import newton, yv, dev
import fl_d
from fl_d import delong
from common import ROOT
lo = lambda o: logit((rankdata(o) - .5) / len(o))
V, Hs = {}, []
def put(n, H, s): V.setdefault(n, np.zeros(len(yv)))[H] = rankdata(s)
for k in range(5):
    z = np.load(ROOT / f"preds/mini_{k}.npz"); I, H = z["I"], z["H"]; Hs.append(H); yt = torch.tensor(yv[I], device=dev, dtype=torch.float32)
    O = {q: lo(z["O_" + q]) for q in ("glmm_a", "glmm_b", "lgb", "V")}; T = {q[2:]: lo(z[q]) for q in z.files if q.startswith("T_")}
    R = {q[2:]: z[q] for q in z.files if q.startswith("T_")}                      # raw logits
    ks = ["glmm_a", "glmm_b", "lgb"]; M = np.column_stack([O[q] for q in ks]); mu, sd = M.mean(0), M.std(0)
    w = newton(torch.tensor((M - mu) / sd, device=dev, dtype=torch.float32), yt, .02)[:-1].cpu().numpy() / sd
    S0 = np.column_stack([T[q] for q in ks]) @ w; S1 = np.column_stack([T[q] for q in ("a_refit", "b_refit", "lgb")]) @ w
    for g in (0, .5, 1, 1.5, 2, 2.5, 3, 4, 5): put(f"stack fold means + {g} x own correction", H, S0 + g * (S1 - S0))
    # transfer: family 2 (lgb on raw) only, corrected with the mixed models' correction (raw logit units)
    D = ((R["a_refit"] - R["glmm_a"]) + (R["b_refit"] - R["glmm_b"])) / 2
    for g in (0, 1, 2, 4): put(f"LGBM alone + {g} x GLMM correction", H, R["lgb"] + g * D)
    # transfer inside the mixed models: correct a with b's correction
    for g in (0, 1, 2): put(f"GLMM a (fold mean) + {g} x b's correction", H, R["glmm_a"] + g * (R["b_refit"] - R["glmm_b"]))
    put("GLMM a refit", H, R["a_refit"])
    print(f"outer {k}: corr of corrections a vs b {np.corrcoef(R['a_refit']-R['glmm_a'], R['b_refit']-R['glmm_b'])[0,1]:.3f}; sd {np.std(R['a_refit']-R['glmm_a']):.3f}; slope refit~foldmean {np.polyfit(R['glmm_a'], R['a_refit'], 1)[0]:.4f}; corr of the correction with the score {np.corrcoef(R['a_refit']-R['glmm_a'], R['glmm_a'])[0,1]:.3f}")
fl_d.yv = yv; base = None
for n in V:
    if n.endswith("+ 0 x own correction") or " + 0 x " in n: base = n
    b = base if " x " in n else "GLMM a (fold mean) + 0 x b's correction"
    d = delong(V[b], V[n]) if n != b else (0, 0)
    print("%-48s unseen AUC %.6f  %+.6f z=%.2f" % (n, np.mean([roc_auc_score(yv[H], V[n][H]) for H in Hs]), *d))
