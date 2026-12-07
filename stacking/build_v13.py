import torch
from scipy.special import logit
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float(); rl = lambda v: logit((rankdata(v) - .5) / len(v))
Xa, na, aa, Xt = members(ex=("me:mlpte_s3", "dh:", "am:megayak_shallow_tree"), test=True)
E = np.load(P / "extra_block.npz"); j = list(E["names"]).index("sd:v6_glm10"); B = [(E["oof"][:, j], E["test"][:, j])]; nm = ["sd:v6_glm10"]
for n in ("mlp", "tabm"): z = np.load(ROOT / f"k10/{n}_k10.npz"); B.append((rl(z["oof"]), rl(z["refit"]))); nm.append("k10:" + n)
for o, t in B: Xa = np.column_stack([Xa, (o - o.mean()) / o.std()]).astype(np.float32); Xt = np.column_stack([Xt, (t - o.mean()) / o.std()]).astype(np.float32)
names = na + nm; auc = np.r_[aa, [roc_auc_score(yv, o) for o, t in B]]; X = torch.tensor(Xa, device=dev); gp = torch.tensor(auc.max() - auc, device=dev) - .00254
TEN = ("am:sameer_glm10f", "sd:v6", "am:sadam_v6", "k10:")
sets = {"v12": ([i for i, n in enumerate(names) if not n.startswith("k10:")], 300), "v13": (list(range(len(names))), 300), "v13_al450": (list(range(len(names))), 450), "clean": ([i for i, n in enumerate(names) if not n.startswith(TEN)], 300), "clean+nets": ([i for i, n in enumerate(names) if not n.startswith(TEN[:3])], 300)}
F = {}
for k, (c, al) in sets.items():
    ct = torch.tensor(c, device=dev); F[k] = (lambda ct, p: lambda a, v: pr(X[v][:, ct], newton(X[a][:, ct], Y[a], .02, p)))(ct, torch.exp(al * gp)[ct])
r, o = nested(F, seeds=CONFIRM, verbose=False)
for k in F:
    if k != "v12": print(k, len(sets[k][0]), "vs v12 %+.6f z=%.2f" % delong(avg(o["v12"]), avg(o[k])))
S = {}
for k, (c, al) in sets.items():
    ct = torch.tensor(c, device=dev); b = newton(X[:, ct], Y, .02, torch.exp(al * gp)[ct]).cpu().numpy(); S[k] = (np.mean(o[k], 0), Xt[:, c] @ b[:-1] + b[-1])
    np.save(P / f"final_{k}_oof.npy", S[k][0]); np.save(P / f"final_{k}_oof1.npy", o[k][0]); np.save(P / f"final_{k}_test.npy", S[k][1])
Z = np.load(P / "stacks_all.npz"); K = list(Z["names"]); g = lambda n: (Z["oof"][:, K.index(n)], Z["test"][:, K.index(n)])
for base in ("clean", "clean+nets"):
    po = .5 * rl(S[base][0]) + .25 * g("davut")[0] + .25 * g("dhan")[0]; pt = .5 * rl(S[base][1]) + .25 * g("davut")[1] + .25 * g("dhan")[1]
    print("pick2", base, "AUC %.6f vs v13 %+.6f z=%.2f" % ((roc_auc_score(yv, po),) + delong(rl(S["v13"][0]), po)), "| test rank corr with v13 %.5f" % np.corrcoef(rankdata(pt), rankdata(S["v13"][1]))[0, 1])
    np.save(P / f"final_pick2_{base}_oof.npy", po); np.save(P / f"final_pick2_{base}_test.npy", pt)
for w in (.1, .2): print("v13 + dhan", w, "%+.6f z=%.2f" % delong(rl(S["v13"][0]), (1 - w) * rl(S["v13"][0]) + w * g("dhan")[0]))
