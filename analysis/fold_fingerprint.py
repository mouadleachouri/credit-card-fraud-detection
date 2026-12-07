"""Which CV split produced each pool member? Every fold model has its own small calibration offset, so the member's
mean residual (after removing a fold-independent function of the raw features) differs between the folds it was
trained with. F statistic per candidate split; null F ~ 1. Flags members whose best split is not ours."""
import json
import numpy as np, pandas as pd, torch
from sklearn.model_selection import KFold, StratifiedKFold
from common import BOOL_COLS, CAT_COLS, NUM_COLS, ROOT, load
X, y, it = load(); yv = y.values; n = len(yv); T = X[it].reset_index(drop=True)
P = ROOT / "pool"; names = list(json.load(open(P / "pool_names.json")))
O = np.load(P / "pool_oof.npy", mmap_mode="r")
B = [np.ones(n)]
for c in NUM_COLS:
    u = T[c].nunique()
    k = pd.factorize(T[c] if u <= 40 else pd.qcut(T[c].rank(method="first"), 40, labels=False))[0]
    B += [(k == j) for j in range(k.max())]
for c in CAT_COLS + BOOL_COLS:
    k = pd.factorize(T[c])[0]; B += [(k == j) for j in range(k.max())]
B += [yv]                                                   # same labels in every stratified fold
B = torch.tensor(np.column_stack(B).astype(np.float32), device="cuda")
G = (B.T @ B).double(); G += torch.eye(len(G), device="cuda", dtype=torch.float64) * 1e-3
def fid(s):
    f = np.zeros(n, int)
    for k, (_, v) in enumerate(s): f[v] = k
    return f
z = np.zeros(n)
parts = {"SKF5_42": fid(StratifiedKFold(5, shuffle=True, random_state=42).split(z, yv))}
for k in (3, 4, 6, 7, 8, 10, 20): parts[f"SKF{k}_42"] = fid(StratifiedKFold(k, shuffle=True, random_state=42).split(z, yv))
for s in (0, 1, 7, 13, 123, 777, 1234, 2023, 2024, 2025, 2026, 2027, 3407, 20261126):
    parts[f"SKF5_{s}"] = fid(StratifiedKFold(5, shuffle=True, random_state=s).split(z, yv))
    parts[f"SKF10_{s}"] = fid(StratifiedKFold(10, shuffle=True, random_state=s).split(z, yv))
parts["KF5_42"] = fid(KFold(5, shuffle=True, random_state=42).split(z)); parts["KF10_42"] = fid(KFold(10, shuffle=True, random_state=42).split(z))
parts["SKF5_noshuf"] = fid(StratifiedKFold(5).split(z, yv))
Pt = {k: torch.tensor(v, device="cuda") for k, v in parts.items()}
F = np.zeros((len(names), len(parts)))
for s in range(0, len(names), 32):
    M = torch.tensor(np.asarray(O[:, s:s + 32]), device="cuda", dtype=torch.float32)
    M = M - B @ torch.linalg.solve(G, (B.T @ M).double()).float()
    M = M - M.mean(0); v = (M ** 2).mean(0)
    for j, (k, f) in enumerate(Pt.items()):
        nk = int(f.max()) + 1; c = torch.bincount(f, minlength=nk).float()
        S = torch.zeros(nk, M.shape[1], device="cuda").index_add_(0, f, M) / c[:, None]
        F[s:s + 32, j] = ((c[:, None] * S ** 2).sum(0) / v / (nk - 1)).cpu().numpy()
D = pd.DataFrame(F, index=names, columns=list(parts))
D.to_csv(P / "fold_fingerprint.csv")
best = D.idxmax(axis=1); bf = D.max(axis=1)
print("strongest split per member:", best[bf > 6].value_counts().to_dict(), "| no detectable fold trace (max F <= 6):", int((bf <= 6).sum()))
print("\nmembers whose strongest trace is NOT our split (F > 4):")
for nme in D.index[(best != "SKF5_42") & (bf > 4)]: print(f"  {nme:45s} ours F={D.loc[nme,'SKF5_42']:7.2f}  best {best[nme]} F={bf[nme]:.2f}")
print("\nno trace of any split:", list(D.index[bf <= 4])[:60])
for nme in ("sd:v6_gb_lgb", "sd:v6_gb_xgb", "am:sadam_v6_gb_lgb", "am:sameer_glm10f"): print(nme, D.loc[nme].round(1).sort_values(ascending=False).head(3).to_dict())
