import time, numpy as np, torch
from dft_lib import *
tx = Texts(); m = load_params(DV / "gpt2tf_f0_params.npz").eval()
vi = np.load(DV / "parts/gpt2tf_f0_val_idx.npy", allow_pickle=False); S = np.load(DV / "parts/gpt2tf_f0_oof_scores.npy", allow_pickle=False)
perm = np.argsort(np.random.default_rng(10000).random((len(vi), tx.nf)), axis=1)
N = 1536; r = torch.tensor(vi[:N], device=dev); p = torch.tensor(perm[:N], device=dev); ref = S[:N, 0, 1] - S[:N, 0, 0]
import contextlib
def run(ctx, bs=192):
    with torch.no_grad(), ctx:
        llr(m, tx, r[:64], p[:64]); torch.cuda.synchronize(); t = time.time()
        q = torch.cat([llr(m, tx, r[i:i+bs], p[i:i+bs])[0] for i in range(0, N, bs)]).float().cpu().numpy()
    return q, 2 * N / (time.time() - t)
for nm, ctx, tf in (("bf16", torch.autocast("cuda", torch.bfloat16), False), ("fp16", torch.autocast("cuda", torch.float16), False),
                    ("fp32+TF32", contextlib.nullcontext(), True), ("fp32", contextlib.nullcontext(), False)):
    torch.backends.cuda.matmul.allow_tf32 = tf
    q, sp = run(ctx)
    print(f"{nm:10s} {sp:5.0f} seq/s  LLR corr with stored {np.corrcoef(q, ref)[0,1]:.6f}  mean |diff| {np.abs(q-ref).mean():.4f}", flush=True)
