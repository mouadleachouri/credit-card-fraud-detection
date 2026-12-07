import time, sys
from glmm_boost import *
a, v = list(folds(y_))[0]
def geff(U, rows):
    r = torch.tensor(rows, device=dev); return torch.stack([u[codes[g][r].long()] for g, u in enumerate(U)], 1).cpu().numpy().astype(np.float32)
def gbase(a, inner, seed, cf=CF):
    za, Ga = np.zeros(len(a)), np.zeros((len(a), len(sizes)), np.float32)
    for i, j in StratifiedKFold(inner, shuffle=True, random_state=seed).split(a, yv[a]):
        z, lam, U, b0, _ = glmm.fit(codes, sizes, Y, torch.tensor(a[i], device=dev), None, cf, None)
        za[j] = z[torch.tensor(a[j], device=dev)].cpu().numpy(); Ga[j] = geff(U, a[j])
    z, lam, U, b0, _ = glmm.fit(codes, sizes, Y, torch.tensor(a, device=dev), None, cf, None)
    return za, Ga, z.cpu().numpy(), geff(U, v), lam
t = time.time(); B = [gbase(a, 10, s) for s in range(2)]; print(f"2 x inner 10: {time.time()-t:.0f}s; inner OOF AUC {[round(roc_auc_score(yv[a], b[0]), 5) for b in B]}, avg {roc_auc_score(yv[a], B[0][0] + B[1][0]):.5f}", flush=True)
lam = B[0][4].cpu().numpy(); use = [g for g in range(len(sizes)) if lam[g] < 1e5]; print("groups with a live effect", len(use), "of", len(sizes))
ci = [ucol.index(col[g]) for g in range(len(sizes))]
def mk(rows, G, z, group):
    F = pd.concat([Xc.iloc[rows].reset_index(drop=True), CNT.iloc[rows].reset_index(drop=True)], axis=1); E = np.zeros((len(rows), len(ucol)), np.float32)
    for g in range(len(sizes)): E[:, ci[g]] += G[:, g]
    D = {"e_" + c: E[:, i] for i, c in enumerate(ucol)}; D["glmm"] = z.astype(np.float32)
    if group: D.update({"g_" + names[g]: G[:, g] for g in use})
    return pd.concat([F, pd.DataFrame(D)], axis=1)
def run(nm, Fa, za, Fv, zv, par={}, R=2400, ret=False):
    t = time.time(); ev = {}
    m = lgb.train(dict(PAR, metric="auc", **par), lgb.Dataset(Fa, yv[a], init_score=za), R, valid_sets=[lgb.Dataset(Fv, yv[v], init_score=zv)], callbacks=[lgb.record_evaluation(ev)])
    q = ev["valid_0"]["auc"]; print(f"{nm:26s} " + " ".join(f"{q[i-1]:.5f}" for i in range(400, R + 1, 400)) + f"  {time.time()-t:.0f}s", flush=True)
    return zv + m.predict(Fv, raw_score=True)
za, Ga, zf, Gv, _ = B[0]
run("inner10 col effects", mk(a, Ga, za, 0), za, mk(v, Gv, zf[v], 0), zf[v])
P1 = run("inner10 + group effects", mk(a, Ga, za, 1), za, mk(v, Gv, zf[v], 1), zf[v])
zm = (B[0][0] + B[1][0]) / 2; Gm = (B[0][1] + B[1][1]) / 2
P2 = run("2-seed avg + group eff", mk(a, Gm, zm, 1), zm, mk(v, Gv, zf[v], 1), zf[v])
P3 = run("  same, ff .2 mcs 500", mk(a, Gm, zm, 1), zm, mk(v, Gv, zf[v], 1), zf[v], dict(feature_fraction=.2, min_child_samples=500))
P4 = run("  same, lr .01", mk(a, Gm, zm, 1), zm, mk(v, Gv, zf[v], 1), zf[v], dict(learning_rate=.01), 3200)
from common import ROOT
import json
n = list(json.load(open(ROOT / "pool/pool_names.json"))); O = np.load(ROOT / "pool/pool_oof.npy", mmap_mode="r")
for m in ("gp:gb_bag5", "sd:v6_gb_lgb"):
    print("rank corr with", m, {k: round(float(np.corrcoef(pd.Series(p).rank(), O[v, n.index(m)].argsort().argsort())[0, 1]), 4) for k, p in (("P1", P1), ("P2", P2), ("P3", P3))})
