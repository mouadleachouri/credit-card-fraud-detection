"""Fraud-balanced generative fine-tuning of fold 0's LM: keep writing rows under their true label, but with half the batch
fraud. Low LR, from the trained weights. Evaluates the hard region after each fraud pass. Usage: balgen.py <fold> <lr> <passes>"""
import sys, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from dft_lib import *
k, lr, passes = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
tx = Texts(); y = tx.y; OWN = ROOT / "external/own_tpu_gpt2_s3031"
m = load_params(OWN / f"gpt2tf_f{k}_params.npz")
vi = np.load(DV / f"parts/gpt2tf_f{k}_val_idx.npy", allow_pickle=False); S = np.load(DV / f"parts/gpt2tf_f{k}_oof_scores.npy", allow_pickle=False).astype(float)
L0 = np.logaddexp.reduce(S[..., 1], 1) - np.logaddexp.reduce(S[..., 0], 1)
top = np.argsort(-L0)[: len(vi) // 4]; rng = np.random.default_rng(1)
ev = np.r_[top[y[vi[top]] == 1], rng.choice(top[y[vi[top]] == 0], 6000, replace=False)]
er, ey = torch.tensor(vi[ev], device=dev), y[vi[ev]]; sv = np.load(ROOT / "pool/stackg_v8_oof.npy")[vi[ev]]
def run(K=2):
    m.eval(); out = np.zeros((len(er), K, 2))
    for kk in range(K):
        g = torch.Generator(device=dev).manual_seed(777 + kk); perm = torch.rand(len(er), tx.nf, device=dev, generator=g).argsort(1)
        for i in range(0, len(er), 192):
            with torch.no_grad(), torch.autocast("cuda", torch.float16): _, s = llr(m, tx, er[i:i+192], perm[i:i+192])
            B = len(s) // 2; out[i:i+B, kk, 0], out[i:i+B, kk, 1] = s[:B].float().cpu(), s[B:].float().cpu()
    return np.logaddexp.reduce(out[..., 1], 1) - np.logaddexp.reduce(out[..., 0], 1)
def tv(cols):
    X = np.column_stack([np.ones(len(ey))] + [(q - q.mean()) / q.std() for q in cols]); w = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ w)); H = X.T @ (X * (p * (1 - p))[:, None]); w = w + np.linalg.solve(H, X.T @ (ey - p))
    return w / np.sqrt(np.diag(np.linalg.inv(H)))
B0 = run(); print(f"base region AUC {roc_auc_score(ey, B0):.5f} z {tv([sv, B0])[2]:+.2f}", flush=True)
a = np.setdiff1d(np.arange(NTR), vi); fr = a[y[a] == 1]; le = a[y[a] == 0]
opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0); sc = torch.amp.GradScaler(init_scale=2.0 ** 12)
g = torch.Generator(device=dev).manual_seed(0); npr = np.random.default_rng(0); tot = passes * (len(fr) // 12); st = 0; t = time.time()
for ep in range(passes):
    fo = npr.permutation(fr); m.train()
    for i in range(0, len(fo) - 11, 12):
        rows = torch.tensor(np.r_[fo[i:i+12], npr.choice(le, 12)], device=dev); lab = torch.tensor([1] * 12 + [0] * 12, device=dev)
        perm = torch.rand(24, tx.nf, device=dev, generator=g).argsort(1)
        ids, ln = tx.build(rows, perm, lab)
        with torch.autocast("cuda", torch.float16): s = m.ll(ids, ln, 1)
        loss = -s.float().sum() / (ln - 1).sum()
        opt.param_groups[0]["lr"] = lr * min(1, (st + 1) / 50) * max(0.05, 1 - st / tot)
        sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); st += 1
    N1 = run(); print(f"pass {ep+1}: region AUC {roc_auc_score(ey, N1):.5f} (diff {roc_auc_score(ey, N1)-roc_auc_score(ey, B0):+.5f}) z {tv([sv, N1])[2]:+.2f}, both: base {tv([sv, B0, N1])[2]:+.2f} new {tv([sv, B0, N1])[3]:+.2f}; {time.time()-t:.0f}s", flush=True)
