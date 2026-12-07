"""Discriminative fine-tuning of a fold's target-first GPT-2. Training rows are drawn by local case-control sampling around
an honest pilot (LR on the in-fold target encodings), so z = LLR + b - pilot is a plain logistic fit on ~balanced rows.
Usage: python dft_train.py <fold> <json cfg>. Reports paired AUC on held-out rows vs the untouched LM after every epoch."""
import json, sys, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import fastlab
from fastlab import newton, std
from dft_lib import *

k = int(sys.argv[1])
C = dict(lr=2e-5, epochs=3, bs=20, mult=1.0, eval_leg=6000, K=2, tag="t0", base="dv", seed=0, wd=0.0, gen=0.0, evals=1, save=0)
C.update(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
BASE = {"dv": DV, "mj": MJ, "own": ROOT / "external/own_tpu_gpt2_s3031"}[C["base"]]
tx = Texts(); y = tx.y; yt = torch.tensor(y, device=dev)
a, v = list(folds(fastlab._y))[k]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
A, V = [], []
for d in ("cache_te", "cache_digit", "cache_digit2", "cache_cnt", "cache_pooled", "cache_joint"):
    z = np.load(ROOT / d / f"fold{k}.npz", allow_pickle=True)
    isc = np.array([str(c).startswith("cnt_") for c in z["cols"]])
    A.append(np.where(isc, z["a"], lg(z["a"]))); V.append(np.where(isc, z["v"], lg(z["v"])))
from common import BOOL_COLS, CAT_COLS
Xr, _, itr = load(); Xr = Xr[itr].reset_index(drop=True)
for c in CAT_COLS + ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes"]:
    for u, nn in Xr[c].value_counts().items():
        if nn >= 300:
            q = (Xr[c].values == u).astype(np.float32); A.append(q[a][:, None]); V.append(q[v][:, None])
for c in BOOL_COLS:
    q = Xr[c].values.astype(np.float32); A.append(q[a][:, None]); V.append(q[v][:, None])
A, V = np.hstack(A).astype(np.float32), np.hstack(V).astype(np.float32)
mu, sd = A.mean(0), A.std(0) + 1e-9
Ag = torch.tensor(np.clip((A - mu) / sd, -12, 12), device=dev)
b = newton(Ag, torch.tensor(y[a], device=dev, dtype=torch.float32), 0.003)
pil = (Ag @ b[:-1].float() + b[-1].float())
pv = torch.tensor(np.clip((V - mu) / sd, -12, 12), device=dev) @ b[:-1].float() + b[-1].float()
print(f"fold {k} pilot AUC train {roc_auc_score(y[a], pil.cpu()):.5f} held-out {roc_auc_score(y[v], pv.cpu()):.5f}", flush=True)
del Ag, A, V; torch.cuda.empty_cache()
at, ya = torch.tensor(a, device=dev), torch.tensor(y[a], device=dev)
acc = (ya.float() - torch.sigmoid(pil)).abs()
print("rows per epoch", int(acc.sum() * C["mult"]), "frauds", int((acc * ya).sum() * C["mult"]), flush=True)
m = load_params(BASE / f"gpt2tf_f{k}_params.npz")
# held-out evaluation rows: top 25% by the stored LM score; all its frauds + a uniform sample of its legit rows
vi = np.load(BASE / f"parts/gpt2tf_f{k}_val_idx.npy", allow_pickle=False)
S = np.load(BASE / f"parts/gpt2tf_f{k}_oof_scores.npy", allow_pickle=False).astype(float)
L0 = np.logaddexp.reduce(S[..., 1], 1) - np.logaddexp.reduce(S[..., 0], 1)
top = np.argsort(-L0)[: len(vi) // 4]
rng = np.random.default_rng(1)
fr, le = top[y[vi[top]] == 1], rng.choice(top[y[vi[top]] == 0], C["eval_leg"], replace=False)
ev = np.r_[fr, le]; er = torch.tensor(vi[ev], device=dev); ey = y[vi[ev]]
sv = np.load(ROOT / "pool/stackg_v8_oof.npy")[vi[ev]]
print(f"eval rows {len(ev)} ({len(fr)} frauds of {y[vi].sum()}); region AUC: stored K=32 {roc_auc_score(ey, L0[ev]):.5f}, v8 stack {roc_auc_score(ey, sv):.5f}", flush=True)
read = lambda q: np.logaddexp.reduce(q[..., 1], 1) - np.logaddexp.reduce(q[..., 0], 1)


def ev_fn():
    with torch.no_grad():
        out = torch.zeros(len(er), C["K"], 2)
        m.eval()
        for kk in range(C["K"]):
            g = torch.Generator(device=dev).manual_seed(777 + kk)
            perm = torch.rand(len(er), tx.nf, device=dev, generator=g).argsort(1)
            for i in range(0, len(er), 192):
                with torch.autocast("cuda", torch.float16):
                    _, s = llr(m, tx, er[i:i + 192], perm[i:i + 192])
                B = len(s) // 2
                out[i:i + B, kk, 0], out[i:i + B, kk, 1] = s[:B].float().cpu(), s[B:].float().cpu()
    return read(out.numpy().astype(float))


def partial(new):
    """does the new score add to the v8 stack? z of its coefficient next to the stack and the base LM"""
    def tv(cols):
        X = np.column_stack([np.ones(len(ey))] + [(q - q.mean()) / q.std() for q in cols]); w = np.zeros(X.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-X @ w)); H = X.T @ (X * (p * (1 - p))[:, None]); w = w + np.linalg.solve(H, X.T @ (ey - p))
        return w / np.sqrt(np.diag(np.linalg.inv(H)))
    f, f1, f2 = tv([sv, B0, new]), tv([sv, B0]), tv([sv, new])
    return f"coef z next to the stack: base LM alone {f1[2]:+.2f}, new LM alone {f2[2]:+.2f} | both: base {f[2]:+.2f} new {f[3]:+.2f}"


t0 = time.time(); B0 = ev_fn()
print(f"base LM K={C['K']}: region AUC {roc_auc_score(ey, B0):.5f} ({time.time()-t0:.0f}s)", flush=True)
bias = torch.nn.Parameter(torch.tensor(float(np.log(y[a].mean() / (1 - y[a].mean()))), device=dev))
opt = torch.optim.AdamW([{"params": m.parameters(), "weight_decay": C["wd"]}, {"params": [bias], "weight_decay": 0.0, "lr": 1e-2}], lr=C["lr"])
sc = torch.amp.GradScaler(init_scale=2.0 ** 10)
g = torch.Generator(device=dev).manual_seed(C["seed"])
npe = int(acc.sum() * C["mult"]) // C["bs"]; total = int(npe * C["epochs"]); step = 0
for ep in range(int(np.ceil(C["epochs"]))):
    pick = (torch.rand(len(at), device=dev, generator=g) < acc * C["mult"]).nonzero()[:, 0]
    pick = pick[torch.randperm(len(pick), device=dev, generator=g)]
    m.train(); run = []
    for i in range(0, len(pick) - C["bs"] + 1, C["bs"]):
        j = pick[i:i + C["bs"]]
        lr = C["lr"] * min(1, (step + 1) / 100) * max(0.05, 1 - step / max(total, 1))
        opt.param_groups[0]["lr"] = lr
        perm = torch.rand(len(j), tx.nf, device=dev, generator=g).argsort(1)
        with torch.autocast("cuda", torch.float16):
            l, s = llr(m, tx, at[j], perm)
        z = l.float() + bias - pil[j]
        loss = F.binary_cross_entropy_with_logits(z, ya[j].float())
        if C["gen"] > 0:                                       # keep writing the row correctly under its true label
            B = len(j); true = torch.where(ya[j] == 1, s[B:].float(), s[:B].float()); loss = loss - C["gen"] * true.mean() / 200
        sc.scale(loss).backward(); sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)
        run.append(loss.item()); step += 1
        if step % 200 == 0: print(f"  step {step}/{total} loss {np.mean(run[-200:]):.4f} {step*C['bs']*2/(time.time()-t0):.0f} seq/s", flush=True)
        if step % max(1, npe // C["evals"]) == 0 or step == total:
            N1 = ev_fn(); m.train()
            print(f"ep {step/npe:.2f}: region AUC {roc_auc_score(ey, N1):.5f} (base {roc_auc_score(ey, B0):.5f}, diff {roc_auc_score(ey, N1)-roc_auc_score(ey, B0):+.5f}); avg base+new {roc_auc_score(ey, rankdata(B0)+rankdata(N1)):.5f}; b={bias.item():.3f}\n   {partial(N1)}", flush=True)
if C["save"]:
    torch.save({"m": {q: w.half().cpu() for q, w in m.state_dict().items()}, "b": bias.item(), "cfg": C}, ROOT / f"lm/dft_{C['tag']}_f{k}.pt")
