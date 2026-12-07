"""Richer readouts of the two public TPU GPT-2 runs that kept raw per-order log-likelihoods [N, K, 2].
Per row: mean and std (ddof=1) of the per-order LLR (min/max/median dropped: they depend on K, which differs OOF vs test), mean log p(row) (typicality, prior-weighted),
mean log p(row|0); plus the 24 per-field LLRs of the mojjeed run. OOF in train order (fold val_idx checked
against our SKF folds), test = mean over the 5 fold models. Writes pool/lmx_<tag>.npz (oof, test, cols).
Read-only on the downloaded files (allow_pickle=False). Usage: python lm_readout.py"""

import numpy as np
from sklearn.metrics import roc_auc_score

from common import ROOT, folds, load

_, y, _ = load()
yv = y.values
N = len(yv)
NT = 299984
pi = yv.mean()
F = list(folds(y))
RUNS = {"dv": ROOT / "external/k_davutkursun_s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep/parts",
        "mj": ROOT / "external/k_mojjeed_gpt-2-storyteller-on-a-tpu-v5e-8/parts"}
ld = lambda p: np.load(p, allow_pickle=False)


def feats(S):
    S = S.astype(np.float64)
    d = S[..., 1] - S[..., 0]
    lse = np.logaddexp(S[..., 0] + np.log(1 - pi), S[..., 1] + np.log(pi))
    return np.column_stack([d.mean(1), d.std(1, ddof=1), lse.mean(1), S[..., 0].mean(1)])


COLS = ["llr_mean", "llr_std", "lse_mean", "ll0_mean"]
for tag, d in RUNS.items():
    cols = list(COLS)
    oof, test = np.zeros((N, len(cols))), np.zeros((NT, len(cols)))
    has_fields = (d / "gpt2tffields_f0_oof.npy").exists()
    if has_fields:
        cols += [f"field{j}" for j in range(24)]
        oof, test = np.zeros((N, len(cols))), np.zeros((NT, len(cols)))
    for k, (a, v) in enumerate(F):
        vi = ld(d / f"gpt2tf_f{k}_val_idx.npy")
        assert np.array_equal(np.sort(vi), np.sort(v)), (tag, k)
        o = feats(ld(d / f"gpt2tf_f{k}_oof_scores.npy"))
        t = feats(ld(d / f"gpt2tf_f{k}_test_scores.npy"))
        if has_fields:
            vf = ld(d / f"gpt2tffields_f{k}_val_idx.npy")
            assert np.array_equal(vf, vi)
            o = np.column_stack([o, ld(d / f"gpt2tffields_f{k}_oof.npy")])
            t = np.column_stack([t, ld(d / f"gpt2tffields_f{k}_test.npy")])
        oof[vi] = o
        test += t / 5
    print(tag, {c: round(roc_auc_score(yv, oof[:, j]), 5) for j, c in enumerate(cols[:4])}, flush=True)
    if has_fields:
        print(tag, "sum fields", round(roc_auc_score(yv, oof[:, 4:].sum(1)), 5),
              "per field", np.round([roc_auc_score(yv, oof[:, 4 + j]) for j in range(24)], 4).tolist())
    np.savez(ROOT / f"pool/lmx_{tag}.npz", oof=oof, test=test, cols=np.array(cols))
