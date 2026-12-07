"""Marginal value of LM seeds vs LM formats, on the clean (no 10-fold) set and the v8 set."""
import torch
from fastlab import *
from fl_d import delong, avg
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
NT = ["lm:tpu_gpt2_s3031", "lm:tpu_gpt2_s2027", "lm:tpu_gpt2", "lm:gpt2_s2026", "lm:masaya_gpt2"]; CO = ["lm:megalm181c", "lm:lm7"]
Xa, na, aa = members(ex=("am:sameer_glm10f", "me:mlpte_s3", "dh:", "sd:v6", "am:sadam_v6"))
X = torch.tensor(Xa, device=dev); lm = [n for n in na if n.startswith("lm:")]; print(lm)
def f(keep):
    c = torch.tensor([i for i, n in enumerate(na) if not n.startswith("lm:") or n in keep], device=dev)
    return lambda a, v: pr(X[v][:, c], newton(X[a][:, c], Y[a], .02))
F = {"all": f(lm), "no LM": f([]), "text x1": f(NT[:1]), "text x2": f(NT[:2]), "text x3": f(NT[:3]), "text x5": f(NT), "compact x1": f(CO[:1]), "compact x2": f(CO), "text x1 + compact x1": f([NT[0], CO[0]]), "text x3 + compact x1": f(NT[:3] + CO[:1]), "text x5 + compact x1": f(NT + CO[:1])}
r, o = nested(F, seeds=[7], verbose=False)
