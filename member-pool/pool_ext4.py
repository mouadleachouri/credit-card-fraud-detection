"""Append our own TPU GPT-2 storyteller run (seed 3031) to the pool as lm:tpu_gpt2_s3031.
Readout: whichever of mean-LLR / logsumexp the existing lm:tpu_gpt2_s2027 member used (checked by correlation).
Run isolated: .venv/bin/python -I member-pool/pool_ext4.py lib"""
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from scipy.special import logit, logsumexp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import ROOT, folds, load

P = ROOT / "pool"
_, y, _ = load()
yv = y.values
F = list(folds(y))
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
mean_llr = lambda S: (S[..., 1] - S[..., 0]).mean(1)
lse = lambda S: logsumexp(S[..., 1], axis=1) - logsumexp(S[..., 0], axis=1)


def assemble(d, read):
    oof, test, aucs = np.full(len(yv), np.nan), np.zeros(299984), []
    for k, (a, v) in enumerate(F):
        vi = np.load(d / f"gpt2tf_f{k}_val_idx.npy", allow_pickle=False)
        assert np.array_equal(np.sort(vi), np.sort(v)), f"fold {k} mismatch"
        S = np.load(d / f"gpt2tf_f{k}_oof_scores.npy", allow_pickle=False).astype(float)
        oof[vi] = read(S)
        aucs.append(roc_auc_score(yv[vi], oof[vi]))
        test += read(np.load(d / f"gpt2tf_f{k}_test_scores.npy", allow_pickle=False).astype(float)) / 5
    assert np.isfinite(oof).all() and np.isfinite(test).all()
    return oof, test, aucs


info = json.load(open(P / "pool_names.json"))
names = list(info)
O = np.load(P / "pool_oof.npy")
T = np.load(P / "pool_test.npy")
assert O.shape[1] == T.shape[1] == len(names) == 423
j = names.index("lm:tpu_gpt2_s2027")
dv = ROOT / "external/k_davutkursun_s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep/parts"
own = ROOT / "external/own_tpu_gpt2_s3031/parts"
best = None
for nm, rd in (("mean_llr", mean_llr), ("lse", lse)):
    o, t, _ = assemble(dv, rd)
    c = (np.corrcoef(L(o), O[:, j])[0, 1], np.corrcoef(L(t), T[:, j])[0, 1])
    print("s2027 readout", nm, "AUC", round(roc_auc_score(yv, o), 6), "corr with pool member (oof, test)", np.round(c, 7))
    if best is None or sum(c) > best[0]:
        best = (sum(c), nm, rd)
print("using readout", best[1])
for nm, rd in (("mean_llr", mean_llr), ("lse", lse)):
    print("s3031", nm, round(roc_auc_score(yv, assemble(own, rd)[0]), 6))
o, t, fa = assemble(own, best[2])
print("s3031 fold AUCs", np.round(fa, 5), "corr with s2027 oof", round(np.corrcoef(L(o), O[:, j])[0, 1], 5),
      "test", round(np.corrcoef(L(t), T[:, j])[0, 1], 5))
assert "lm:tpu_gpt2_s3031" not in info
info["lm:tpu_gpt2_s3031"] = roc_auc_score(yv, o)
np.save(P / "pool_oof.npy", np.column_stack([O, L(o).astype(np.float32)]).astype(np.float32))
np.save(P / "pool_test.npy", np.column_stack([T, L(t).astype(np.float32)]).astype(np.float32))
json.dump(info, open(P / "pool_names.json", "w"), indent=0)
print("pool size", len(info))
