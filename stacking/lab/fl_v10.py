"""Candidate v10: v8 members - the OOF/test-mismatched one + 20-fold mixed model, strength prior. Confirm seeds only."""
import torch
from scipy.special import logit
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
lo = lambda o: std(logit((rankdata(o) - .5) / len(o))[:, None])
Xa, na, aa, Xt = members(test=True)
G = np.load(ROOT / "preds/glmmK_a20.npz"); g, gt = lo(G["oof"]), lo(G["refit"])
X = torch.tensor(np.column_stack([Xa, g]), device=dev); d = Xa.shape[1]
bad = [i for i, n in enumerate(na) if n == "am:megayak_shallow_tree"]; keep = [i for i in range(d + 1) if i not in bad]
q = np.r_[aa, roc_auc_score(yv, G["oof"])]; gp = torch.tensor(q.max() - q, device=dev); pen = torch.exp(300 * (gp - gp[:d].mean()))
def f(c, p=None):
    c = torch.tensor(c, device=dev); return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02, None if p is None else p[c]))
F = {"v8": f(list(range(d))), "-mismatch": f([i for i in range(d) if i not in bad]), "+glmm20": f(keep), "+prior": f(list(range(d)), pen), "v10": f(keep, pen)}
r, o = nested(F, seeds=CONFIRM, verbose=False)
for k in F:
    if k != "v8": print(k, "diff %+.6f z=%.2f" % delong(avg(o["v8"]), avg(o[k])))
c = torch.tensor(keep, device=dev); b = newton(X[:, c], Y, .02, pen[c]); Z = np.column_stack([Xt, gt])[:, keep]
np.save(P / "stackg_v10_test.npy", Z @ b[:-1].cpu().numpy() + float(b[-1])); np.save(P / "stackg_v10_oof.npy", o["v10"][0])
s8 = np.load(P / "stackg_v8_test.npy"); print("members", len(keep), "| test rank corr with v8 %.6f" % np.corrcoef(rankdata(s8), rankdata(np.load(P / "stackg_v10_test.npy")))[0, 1])
