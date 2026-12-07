"""Fold-k weight soups: average the weights of LMs fine-tuned from the same replica, score the hard region, compare with
each LM and with the average of their outputs (same rows, same column orders). Usage: python soup_test.py <fold>"""
import itertools
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from dft_lib import *

k = int(sys.argv[1])
OWN = ROOT / "external/own_tpu_gpt2_s3031"
tx = Texts()
y = tx.y
paths = {"dv": DV / f"gpt2tf_f{k}_params.npz", "mj": MJ / f"gpt2tf_f{k}_params.npz", "own": OWN / f"gpt2tf_f{k}_params.npz"}
paths = {q: p for q, p in paths.items() if p.exists() and p.stat().st_size > 1.6e8}
print(list(paths))
W = {}
for q, p in paths.items():
    try:
        W[q] = {n: w.detach().clone() for n, w in load_params(p).state_dict().items()}
    except Exception as e:
        print("skip", q, e)
for a, b in itertools.combinations(W, 2):
    num = sum(((W[a][n] - W[b][n]) ** 2).sum() for n in W[a]).sqrt().item()
    den = sum((W[a][n] ** 2).sum() for n in W[a]).sqrt().item()
    print(f"weight distance {a}-{b}: {num:.1f} (norm {den:.1f})")
vi = np.load(DV / f"parts/gpt2tf_f{k}_val_idx.npy", allow_pickle=False)
S = np.load(DV / f"parts/gpt2tf_f{k}_oof_scores.npy", allow_pickle=False).astype(float)
L0 = np.logaddexp.reduce(S[..., 1], 1) - np.logaddexp.reduce(S[..., 0], 1)
top = np.argsort(-L0)[: len(vi) // 4]
rng = np.random.default_rng(1)
ev = np.r_[top[y[vi[top]] == 1], rng.choice(top[y[vi[top]] == 0], 6000, replace=False)]
er, ey = torch.tensor(vi[ev], device=dev), y[vi[ev]]
sv = np.load(ROOT / "pool/stackg_v8_oof.npy")[vi[ev]]
m = GPT2().to(dev)


def run(sd, K=2):
    m.load_state_dict(sd)
    m.eval()
    out = np.zeros((len(er), K, 2))
    for kk in range(K):
        g = torch.Generator(device=dev).manual_seed(777 + kk)
        perm = torch.rand(len(er), tx.nf, device=dev, generator=g).argsort(1)
        for i in range(0, len(er), 192):
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                _, s = llr(m, tx, er[i:i + 192], perm[i:i + 192])
            B = len(s) // 2
            out[i:i + B, kk, 0], out[i:i + B, kk, 1] = s[:B].float().cpu(), s[B:].float().cpu()
    return np.logaddexp.reduce(out[..., 1], 1) - np.logaddexp.reduce(out[..., 0], 1)


def tv(cols):
    X = np.column_stack([np.ones(len(ey))] + [(q - q.mean()) / q.std() for q in cols])
    w = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None])
        w = w + np.linalg.solve(H, X.T @ (ey - p))
    return w / np.sqrt(np.diag(np.linalg.inv(H)))


R = {}
for q in W:
    R[q] = run(W[q])
    print(f"{q:8s} region AUC {roc_auc_score(ey, R[q]):.5f}  z next to stack {tv([sv, R[q]])[2]:+.2f}", flush=True)
avg = sum(R.values()) / len(R)
print(f"avg of outputs ({len(R)}): {roc_auc_score(ey, avg):.5f}  z {tv([sv, avg])[2]:+.2f}")
mix = lambda qs: {n: sum(W[q][n] for q in qs) / len(qs) for n in W[qs[0]]}
for r in range(2, len(W) + 1):
    for qs in itertools.combinations(W, r):
        s = run(mix(qs))
        print(f"SOUP {'+'.join(qs):12s} region AUC {roc_auc_score(ey, s):.5f}  z next to stack {tv([sv, s])[2]:+.2f} | "
              f"next to stack and avg outputs {tv([sv, avg, s])[3]:+.2f}", flush=True)
