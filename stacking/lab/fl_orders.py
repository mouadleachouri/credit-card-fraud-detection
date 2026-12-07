"""Does more column orders per LM still help the stack? Rebuild our two TPU LMs with K = 4, 8, 16, 32 orders out of fold."""
import torch, json
from scipy.special import logit, logsumexp
from scipy.stats import rankdata
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa = members(ex=("me:mlpte_s3", "dh:", "am:megayak_shallow_tree"))
X = torch.tensor(Xa, device=dev); pe = torch.exp(300 * (torch.tensor(aa.max() - aa, device=dev) - .00254))
R = {"lm:tpu_gpt2_s3031": "external/own_tpu_gpt2_s3031/parts", "lm:tpu_gpt2_s4047": "external/own_tpu_gpt2_s4047/parts", "lm:tpu_gpt2_s2027": "external/k_davutkursun_s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep/parts"}
lo = lambda o: std(logit((rankdata(o) - .5) / len(o))[:, None])[:, 0]
F = {}
def f(M): return lambda a, v: pr(M[v], newton(M[a], Y[a], .02, pe))
for K in (32, 4, 8, 16):
    M = X.clone()
    for n, d in R.items():
        o = np.zeros(len(yv))
        for k in range(5):
            S = np.load(ROOT / d / f"gpt2tf_f{k}_oof_scores.npy", allow_pickle=False)[:, :K].astype(float); o[np.load(ROOT / d / f"gpt2tf_f{k}_val_idx.npy", allow_pickle=False)] = logsumexp(S[..., 1], axis=1) - logsumexp(S[..., 0], axis=1)
        M[:, na.index(n)] = torch.tensor(lo(o), device=dev)
    F[f"K{K}"] = f(M)
    r, o_ = nested({f"K{K}": F[f"K{K}"]}, seeds=[7, 8], verbose=False); del M; F.clear(); torch.cuda.empty_cache()
