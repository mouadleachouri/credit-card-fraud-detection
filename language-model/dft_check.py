import time, numpy as np, torch
from dft_lib import *
t = time.time(); tx = Texts(); print("texts", f"{time.time()-t:.0f}s vocab", len(tx.vocab), "fragments", len(tx.G), "fmax", tx.fmax, "lab_len", tx.lab_len)
m = load_params(DV / "gpt2tf_f0_params.npz")
vi = np.load(DV / "parts/gpt2tf_f0_val_idx.npy", allow_pickle=False); S = np.load(DV / "parts/gpt2tf_f0_oof_scores.npy", allow_pickle=False)
# exact replay of the notebook's column orders for k=0, first rows
rng = np.random.default_rng(10 * 1000 + 0); perm = np.argsort(rng.random((len(vi), tx.nf)), axis=1)
r = torch.tensor(vi[:1024], device=dev); p = torch.tensor(perm[:1024], device=dev)
m.eval()
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    t = time.time(); s = torch.cat([torch.stack([x[len(x)//2*0:len(x)//2], x[len(x)//2:]], 1) for x in (llr(m, tx, r[i:i+192], p[i:i+192])[1] for i in range(0, 1024, 192))]).float().cpu().numpy(); torch.cuda.synchronize()
    print("scoring speed %.0f sequences/s" % (2048 / (time.time() - t)))
d = s - S[:1024, 0]
print("replay vs stored: |LL diff| mean %.4f max %.4f | LLR corr %.7f, mean |LLR diff| %.5f" % (np.abs(d).mean(), np.abs(d).max(), np.corrcoef(s[:,1]-s[:,0], S[:1024,0,1]-S[:1024,0,0])[0,1], np.abs((s[:,1]-s[:,0])-(S[:1024,0,1]-S[:1024,0,0])).mean()))
print("peak GB", torch.cuda.max_memory_allocated()/2**30)
# training speed
m.train(); opt = torch.optim.AdamW(m.parameters(), lr=1e-6)
for bs in (24, 40):
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    for _ in range(6):
        rr = torch.randint(0, NTR, (bs,), device=dev); pp = torch.rand(bs, tx.nf, device=dev).argsort(1)
        with torch.autocast("cuda", torch.bfloat16): l, _ = llr(m, tx, rr, pp)
        F.softplus(-l).mean().backward(); opt.step(); opt.zero_grad()
    torch.cuda.synchronize(); print(f"train bs {bs} rows: {6*bs*2/(time.time()-t):.0f} sequences/s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
