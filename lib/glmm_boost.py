"""Mixed-model boost: EB mixed model (GPU) -> shallow LightGBM started from its logit. Training rows use inner K-fold logits
and column effects (so the trees never see in-sample effects). Features: raw columns, per-column effects, value counts."""
import json, sys, time
import lightgbm as lgb
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import glmm
from common import ROOT, cat_codes, folds, load
dev = "cuda"
CF = dict(glmm.cfg, sweeps=80, kappa=0.8, drop="P25,P8")
X_, y_, it_ = load(); yv = y_.values; N, NT = len(yv), 299984
Xc = cat_codes(X_.drop(columns=["id"]))
Xc = pd.concat([Xc[it_], Xc[~it_]], ignore_index=True)
codes, sizes, names = glmm.load_codes(CF["drop"], test=True)
Y = torch.tensor(np.r_[yv, np.zeros(NT)], device=dev, dtype=torch.float32)
col = [n.split("|")[0] for n in names]; ucol = list(dict.fromkeys(col))
CNT = {}
for g, n in enumerate(names):
    if n.endswith(("|exact", "|dec", "|last2", "|pre3", "|pre4", "|tok2", "|int")) and sizes[g] > 30:
        c = torch.bincount(codes[g].long(), minlength=sizes[g]); CNT["cnt_" + n] = torch.log1p(c[codes[g].long()].float()).cpu().numpy().astype(np.float32)
CNT = pd.DataFrame(CNT)


def effects(U, rows):
    """per-column sum of the group effects [len(rows), n_columns]"""
    E = torch.zeros(len(rows), len(ucol), device=dev); r = torch.tensor(rows, device=dev)
    for g, u in enumerate(U): E[:, ucol.index(col[g])] += u[codes[g][r].long()]
    return E.cpu().numpy()


def base(a, inner=5, seed=0, cf=CF):
    """inner out-of-fold logits/effects for the training rows a, and full-fit ones for every row"""
    za, Ea = np.zeros(len(a)), np.zeros((len(a), len(ucol)), np.float32)
    for i, j in StratifiedKFold(inner, shuffle=True, random_state=seed).split(a, yv[a]):
        z, lam, U, b0, _ = glmm.fit(codes, sizes, Y, torch.tensor(a[i], device=dev), None, cf, None)
        za[j] = z[torch.tensor(a[j], device=dev)].cpu().numpy(); Ea[j] = effects(U, a[j])
    z, lam, U, b0, _ = glmm.fit(codes, sizes, Y, torch.tensor(a, device=dev), None, cf, None)
    return za, Ea, z.cpu().numpy(), U


def feats(rows, E, z):
    F = pd.concat([Xc.iloc[rows].reset_index(drop=True), CNT.iloc[rows].reset_index(drop=True)], axis=1)
    for i, c in enumerate(ucol): F["e_" + c] = E[:, i].astype(np.float32)
    F["glmm"] = z.astype(np.float32)
    return F


PAR = dict(objective="binary", learning_rate=0.02, max_depth=3, num_leaves=4, min_child_samples=200, feature_fraction=0.4, bagging_fraction=0.8,
           bagging_freq=1, lambda_l2=10.0, max_cat_to_onehot=16, verbose=-1, n_jobs=11)


def boost(a, pred, rounds=1200, seeds=1, seed=0, par=PAR, inner=5, valid=None, cf=CF, log=False):
    za, Ea, zf, U = base(a, inner, seed, cf)
    Fa = feats(a, Ea, za); out = {k: np.zeros(len(r)) for k, r in pred.items()}; Fp = {k: feats(r, effects(U, r), zf[r]) for k, r in pred.items()}
    for s in range(seeds):
        ds = lgb.Dataset(Fa, yv[a], init_score=za, free_raw_data=False)
        cb = []
        if log and valid: cb = [lgb.log_evaluation(200)]; vs = [lgb.Dataset(Fp[valid], yv[pred[valid]], init_score=zf[pred[valid]])]
        m = lgb.train(dict(par, seed=100 * seed + s, metric="auc"), ds, rounds, valid_sets=vs if log and valid else None, callbacks=cb)
        for k, r in pred.items(): out[k] += (zf[r] + m.predict(Fp[k], raw_score=True)) / seeds
    return out, {k: zf[r] for k, r in pred.items()}


if __name__ == "__main__":
    a, v = list(folds(y_))[0]; t = time.time()
    za, Ea, zf, U = base(a); print(f"base {time.time()-t:.0f}s: inner OOF AUC {roc_auc_score(yv[a], za):.5f}, val {roc_auc_score(yv[v], zf[v]):.5f}; counts {CNT.shape[1]}, effects {len(ucol)}", flush=True)
    Fa, Fv = feats(a, Ea, za), feats(v, effects(U, v), zf[v])
    for nm, par, drop in (("base", {}, ()), ("no counts", {}, ("cnt_",)), ("no effects", {}, ("e_",)), ("depth2", {"max_depth": 2}, ()), ("leaves 8", {"max_depth": 4, "num_leaves": 8}, ())):
        keep = [c for c in Fa.columns if not c.startswith(drop)] if drop else list(Fa.columns); t = time.time(); ev = {}
        m = lgb.train(dict(PAR, metric="auc", **par), lgb.Dataset(Fa[keep], yv[a], init_score=za), 2000, valid_sets=[lgb.Dataset(Fv[keep], yv[v], init_score=zf[v])], callbacks=[lgb.record_evaluation(ev)])
        q = ev["valid_0"]["auc"]; print(f"{nm:11s} fold 0 AUC at 400/800/1200/1600/2000 rounds: " + " ".join(f"{q[i-1]:.5f}" for i in (400, 800, 1200, 1600, 2000)) + f"  {time.time()-t:.0f}s", flush=True)
