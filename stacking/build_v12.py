"""v12 / v12clean: v8 members + s4047 (- mismatched one) [+ 10-fold GLMs], strength prior, C=0.02. Nested OOF on CONFIRM seeds, full refit test."""
import torch
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa, Xt = members(ex=("me:mlpte_s3", "dh:", "am:megayak_shallow_tree"), test=True)
E = np.load(P / "extra_block.npz"); en = list(E["names"]); j = en.index("sd:v6_glm10"); e, et = E["oof"][:, j], E["test"][:, j]
Xa = np.column_stack([Xa, (e - e.mean()) / e.std()]).astype(np.float32); Xt = np.column_stack([Xt, (et - e.mean()) / e.std()]).astype(np.float32)
names = na + ["sd:v6_glm10"]; auc = np.r_[aa, roc_auc_score(yv, e)]
X = torch.tensor(Xa, device=dev); pe = torch.exp(300 * (torch.tensor(auc.max() - auc, device=dev) - 0.00254))
sets = {"v8": [i for i, n in enumerate(names) if n not in ("am:sameer_glm10f", "sd:v6_glm10", "lm:tpu_gpt2_s4047")], "v11": [i for i, n in enumerate(names) if n not in ("am:sameer_glm10f", "sd:v6_glm10")], "v12": list(range(len(names))),
        "v12clean": [i for i, n in enumerate(names) if n not in ("am:sameer_glm10f", "sd:v6_glm10") and "v6_gb" not in n]}
F = {}
for k, c in sets.items():
    ct = torch.tensor(c, device=dev); F[k] = (lambda ct, p: lambda a, v: pr(X[v][:, ct], newton(X[a][:, ct], Y[a], .02, p)))(ct, None if k == "v8" else pe[ct])
r, o = nested(F, seeds=CONFIRM, verbose=False)
for k in F:
    if k != "v8": print(k, len(sets[k]), "vs v8 %+.6f z=%.2f" % delong(avg(o["v8"]), avg(o[k])))
for k, c in sets.items():
    ct = torch.tensor(c, device=dev); b = newton(X[:, ct], Y, .02, None if k == "v8" else pe[ct]).cpu().numpy()
    np.save(P / f"stackg_{k}n_oof.npy", np.mean(o[k], 0)); np.save(P / f"stackg_{k}n_test.npy", Xt[:, c] @ b[:-1] + b[-1])
    s1 = o[k][0]; np.save(P / f"stackg_{k}n_oof1.npy", s1)
