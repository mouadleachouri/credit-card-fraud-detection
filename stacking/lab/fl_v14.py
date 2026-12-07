"""Further stacker ideas on the v12 set (search seeds): prior strength, LM orders K, non-negative weights, pairwise AUC objective."""
import json, torch
from scipy.special import logit, logsumexp
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa = members(ex=("me:mlpte_s3", "dh:", "am:megayak_shallow_tree"))
E = np.load(P / "extra_block.npz"); j = list(E["names"]).index("sd:v6_glm10"); e = E["oof"][:, j]
Xa = np.column_stack([Xa, std(e[:, None])]); names = na + ["sd:v6_glm10"]; auc = np.r_[aa, roc_auc_score(yv, e)]; d = Xa.shape[1]
X = torch.tensor(Xa, device=dev); gp = torch.tensor(auc.max() - auc, device=dev) - 0.00254; pe = torch.exp(300 * gp)
f = lambda C, p: (lambda a, v: pr(X[v], newton(X[a], Y[a], C, p)))
F = {"v12": f(.02, pe)}
for al in (150, 450, 600): F[f"al{al}"] = f(.02, torch.exp(al * gp))
for C in (.012, .03, .045): F[f"C{C}"] = f(C, pe)
def nn(a, v):                                     # non-negative weights: iterated active set
    act = torch.ones(d, dtype=torch.bool, device=dev); Xs, ya = X[a], Y[a]
    for _ in range(12):
        b = newton(Xs[:, act], ya, .05, pe[act], tol=1e-6); neg = b[:-1] < 0
        if not neg.any(): break
        i = act.nonzero()[:, 0]; act[i[neg]] = False
    return pr(X[v][:, act], b)
F["nonneg"] = nn
def pair(lam, steps=30):
    def h(a, v):
        Xs, ya = X[a], Y[a]; b0 = newton(Xs, ya, .02, pe)[:-1].float(); s = Xs @ b0
        pos = (ya == 1).nonzero()[:, 0]; neg = (ya == 0).nonzero()[:, 0]; w = torch.sigmoid(s[neg] - s.mean() - 2); g = torch.Generator(device=dev).manual_seed(0)
        q = (torch.sigmoid(s[neg] + 3)).clamp_min(.01); q = q / q.sum() * 60000; ng = neg[torch.rand(len(neg), device=dev, generator=g) < q]; wt = 1 / q[(torch.isin(neg, ng))].clamp_max(1)
        Xp, Xn = Xs[pos], Xs[ng]; b = b0.clone().requires_grad_(True); pf = pe.float()
        o = torch.optim.LBFGS([b], lr=1, max_iter=steps, history_size=10, line_search_fn="strong_wolfe")
        def c():
            o.zero_grad(); sp, sn = Xp @ b, Xn @ b; L = 0.; G = torch.zeros_like(b)
            gp_, gn_ = torch.zeros_like(sp), torch.zeros_like(sn)
            with torch.no_grad():
                for i in range(0, len(sp), 1500):
                    D = sn[None] - sp[i:i + 1500, None]; L += (torch.nn.functional.softplus(D) * wt).sum(); S = torch.sigmoid(D) * wt; gp_[i:i + 1500] -= S.sum(1); gn_ += S.sum(0)
                Z = len(sp) * wt.sum(); b.grad = (Xp.T @ gp_ + Xn.T @ gn_) / Z + lam * pf * b; return L / Z + .5 * lam * (pf * b * b).sum()
        o.step(c); return X[v] @ b.detach()
    return h
for l in (3e-6, 1e-5, 3e-5): F[f"pair{l}"] = pair(l)
r, o = nested(F, seeds=[7], verbose=False)
for k in F:
    if k != "v12": print(k, "diff %+.6f z=%.2f" % delong(o["v12"][0], o[k][0]))
np.save(P / "v12_names.npy", np.array(names))
