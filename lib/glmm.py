"""Empirical-Bayes mixed logistic model on 465 key groups (joint fit, learned shrinkage per group), GPU Gauss-Seidel.
Optional fixed-effect offsets (e.g. the LM logit). Usage: python glmm.py <tag> <folds> [json cfg]"""
import json, sys, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load
dev = "cuda"
cfg = dict(sweeps=24, lam0=1000.0, lmin=3.0, lmax=1e6, kappa=1.0, offset="", drop="", eb_from=4, test=0, damp=1.0, ridge=20.0, eb_to=10**6, mult=1.0)


def fit(codes, sizes, y, a, X=None, cfg=cfg, log=None, off=None):
    """codes [G, N] int32 on the GPU (all rows), a = training row index. Returns z for every row, lambdas."""
    N = codes.shape[1]
    ya = y[a]
    z = torch.zeros(N, device=dev)
    b0 = torch.logit(ya.mean())
    z += b0
    if off is not None: z = z + off
    U = [torch.zeros(s, device=dev) for s in sizes]
    lam = torch.full((len(sizes),), float(cfg["lam0"]), device=dev)
    bX = None if X is None else torch.zeros(X.shape[1], device=dev)
    za = z[a].clone()
    ca = codes[:, a]                                                      # [G, n_train]
    Xa = None if X is None else X[a]
    order = list(range(len(sizes)))
    for sw in range(cfg["sweeps"]):
        if sw: order = order[::-1]
        if sw == cfg["eb_to"]: lam = lam * cfg["mult"]
        if Xa is not None:                                                # fixed effects: full Newton step
            p = torch.sigmoid(za); h = p * (1 - p)
            H = (Xa.T @ (Xa * h[:, None])).double() + cfg["ridge"] * torch.eye(Xa.shape[1], device=dev, dtype=torch.float64); g = (Xa.T @ (ya - p)).double() - cfg["ridge"] * bX.double()
            d = torch.linalg.solve(H, g).float(); st = Xa @ d; f = min(1.0, 3.0 / float(st.abs().max() + 1e-9)); bX += f * d; za += f * st
        ch = 0.0
        for g in order:
            c = ca[g].long()
            p = torch.sigmoid(za); h = p * (1 - p)
            G = torch.zeros(sizes[g], device=dev).index_add_(0, c, ya - p)
            Hh = torch.zeros(sizes[g], device=dev).index_add_(0, c, h)
            lg = lam[g] * cfg["kappa"]
            d = cfg["damp"] * (G - lg * U[g]) / (Hh + lg)
            d = d.clamp(-1, 1)
            U[g] += d; za += d[c]; ch = max(ch, float(d.abs().max()) if sw % 8 == 7 else 0)
            if cfg["eb_from"] <= sw < cfg["eb_to"]:
                m = (Hh > 0).float()
                gam = ((Hh / (Hh + lg)) * m).sum().clamp_min(0.05)          # effective number of determined levels (MacKay)
                tau2 = (U[g] ** 2).sum() / gam
                new = (1 / tau2.clamp_min(1e-9)).clamp(cfg["lmin"], cfg["lmax"])
                lam[g] = torch.exp(0.5 * torch.log(lam[g]) + 0.5 * torch.log(new))
        p = torch.sigmoid(za); d0 = (ya - p).sum() / (p * (1 - p)).sum(); za += d0; b0 = b0 + d0
        if log is not None and (sw % 4 == 3 or sw == cfg["sweeps"] - 1):
            log(sw, predict(codes, U, b0, X, bX, off))
    return predict(codes, U, b0, X, bX, off), lam, U, b0, bX


def predict(codes, U, b0, X, bX, off):
    z = torch.zeros(codes.shape[1], device=dev) + b0
    if off is not None: z = z + off
    for g, u in enumerate(U): z += u[codes[g].long()]
    return z if X is None else z + X @ bX


def load_codes(drop="", test=False):
    k = np.load(ROOT / "glmm_keys.npz", allow_pickle=True)
    C, names = k["codes"], list(k["names"])
    keep = [i for i, n in enumerate(names) if not any(d and d in n for d in drop.split(","))]
    C = C[:, keep] if test else C[:699960, keep]
    sizes = (C.max(0) + 1).tolist()
    return torch.tensor(np.ascontiguousarray(C.T), device=dev), sizes, [names[i] for i in keep]


if __name__ == "__main__":
    tag, fl = sys.argv[1], [int(q) for q in sys.argv[2].split(",")]
    cfg.update(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
    _, y, _ = load(); yv = y.values
    Y = torch.tensor(yv, device=dev, dtype=torch.float32)
    codes, sizes, names = load_codes(cfg["drop"])
    print("groups", len(names), "levels", sum(sizes), flush=True)
    X = None
    if cfg["offset"]:
        names_p = list(json.load(open(ROOT / "pool/pool_names.json"))); O = np.load(ROOT / "pool/pool_oof.npy", mmap_mode="r")
        idx = [i for i, n in enumerate(names_p) if n in cfg["offset"].split("+") or any(q.endswith("*") and n.startswith(q[:-1]) for q in cfg["offset"].split("+"))]
        M = np.asarray(O[:, idx], float); s = M.mean(1); s = (s - s.mean()) / s.std()
        kn = np.quantile(s, [.5, .8, .9, .95, .98, .99, .997]); B = np.column_stack([s] + [np.maximum(0, s - q) for q in kn])
        X = torch.tensor((B - B.mean(0)) / B.std(0), device=dev, dtype=torch.float32); print("offset members", len(idx))
    oof = np.full(len(yv), np.nan); t0 = time.time()
    for k, (a, v) in enumerate(folds(y)):
        if k not in fl: continue
        lg = lambda sw, z: print(f"  fold {k} sweep {sw+1}: val {roc_auc_score(yv[v], z[v].cpu().numpy()):.5f}  train {roc_auc_score(yv[a], z[a].cpu().numpy()):.5f}  {time.time()-t0:.0f}s", flush=True)
        z, lam, U, b0, bX = fit(codes, sizes, Y, torch.tensor(a, device=dev), X, cfg, lg)
        oof[v] = z[v].cpu().numpy()
        if k == fl[0]:
            o = torch.argsort(lam).tolist(); print("least shrunk groups:", [(names[i], round(float(lam[i]), 1)) for i in o[:14]], "| groups at the cap:", int((lam >= cfg["lmax"] * .9).sum()))
    ok = ~np.isnan(oof)
    if ok.all():
        print(tag, "OOF AUC", round(roc_auc_score(yv, oof), 6)); np.save(ROOT / f"preds/glmm_{tag}_oof.npy", oof)
