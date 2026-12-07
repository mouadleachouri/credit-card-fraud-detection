import sys
sys.path.insert(0, sys.argv[1])
import json
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from common import ROOT
P = ROOT / "pool"; rl = lambda v: logit((rankdata(v) - .5) / len(v)); n = list(json.load(open(P / "pool_names.json"))); O, T = np.load(P / "pool_oof.npy", mmap_mode="r"), np.load(P / "pool_test.npy", mmap_mode="r"); E = np.load(P / "extra_block.npz"); en = list(E["names"])
ref = ["sd:v6_gb_lgb", "gp:gb_bag5", "gpa:gb_s4", "lm:tpu_gpt2_s3031", "lm:tpu_gpt2_s2027", "lm:gpt2_s2026", "lm:megalm181c", "nx:glmboost_pair_cnt", "mk:glm_boost", "dk:realmlp", "wn:realmlp_bpe_v2"]
Ro, Rt = np.column_stack([O[:, n.index(r)] for r in ref]), np.column_stack([T[:, n.index(r)] for r in ref])
new = {"lm:tpu_gpt2_s4047": (O[:, n.index("lm:tpu_gpt2_s4047")], T[:, n.index("lm:tpu_gpt2_s4047")]), "am:sameer_glm10f": (O[:, n.index("am:sameer_glm10f")], T[:, n.index("am:sameer_glm10f")]), "sd:v6_glm10": (E["oof"][:, en.index("sd:v6_glm10")], E["test"][:, en.index("sd:v6_glm10")])}
for k in ("mlp", "tabm"): z = np.load(ROOT / f"k10/{k}_k10.npz"); new["k10:" + k] = (rl(z["oof"]), rl(z["refit"]))
print("new member: mean (1-corr)x1e4 to 11 reference members, OOF -> test (a jump up would be a mismatch)")
for k, (o, t) in new.items(): print("  %-20s %.1f -> %.1f" % (k, np.mean([(1 - np.corrcoef(o, Ro[:, i])[0, 1]) * 1e4 for i in range(len(ref))]), np.mean([(1 - np.corrcoef(t, Rt[:, i])[0, 1]) * 1e4 for i in range(len(ref))])))
print("reference level:", "%.1f -> %.1f" % tuple(np.mean([(1 - np.corrcoef(M[:, i], M[:, j])[0, 1]) * 1e4 for i in range(len(ref)) for j in range(i)]) for M in (Ro, Rt)))
for k in ("v13_al450", "pick2_clean"):
    o, t = np.load(P / f"final_{k}_oof.npy"), np.load(P / f"final_{k}_test.npy"); print(k, "finite", np.isfinite(t).all(), "OOF vs test score quantiles", [(round(float(np.quantile(o, q)), 2), round(float(np.quantile(t, q)), 2)) for q in (.1, .5, .9, .99)])
