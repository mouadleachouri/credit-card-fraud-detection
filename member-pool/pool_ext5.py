"""Append our second TPU GPT-2 run (seed 4047) as lm:tpu_gpt2_s4047, logsumexp readout. python -I pool_ext5.py <lib dir>"""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from scipy.special import logit, logsumexp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load
P = ROOT / "pool"; _, y, _ = load(); yv = y.values; d = ROOT / "external/own_tpu_gpt2_s4047/parts"
L = lambda v: logit((rankdata(v) - .5) / len(v)); lse = lambda S: logsumexp(S[..., 1], axis=1) - logsumexp(S[..., 0], axis=1)
oof, test, fa = np.full(len(yv), np.nan), np.zeros(299984), []
for k, (a, v) in enumerate(folds(y)):
    vi = np.load(d / f"gpt2tf_f{k}_val_idx.npy", allow_pickle=False); assert np.array_equal(np.sort(vi), np.sort(v))
    oof[vi] = lse(np.load(d / f"gpt2tf_f{k}_oof_scores.npy", allow_pickle=False).astype(float)); fa.append(round(roc_auc_score(yv[vi], oof[vi]), 5))
    test += lse(np.load(d / f"gpt2tf_f{k}_test_scores.npy", allow_pickle=False).astype(float)) / 5
assert np.isfinite(oof).all() and np.isfinite(test).all()
info = json.load(open(P / "pool_names.json")); assert "lm:tpu_gpt2_s4047" not in info
O, T = np.load(P / "pool_oof.npy"), np.load(P / "pool_test.npy"); assert O.shape[1] == len(info) == 424
info["lm:tpu_gpt2_s4047"] = roc_auc_score(yv, oof); print("AUC", info["lm:tpu_gpt2_s4047"], fa)
np.save(P / "pool_oof.npy", np.column_stack([O, L(oof).astype(np.float32)]).astype(np.float32)); np.save(P / "pool_test.npy", np.column_stack([T, L(test).astype(np.float32)]).astype(np.float32))
json.dump(info, open(P / "pool_names.json", "w"), indent=0); print("pool", len(info))
