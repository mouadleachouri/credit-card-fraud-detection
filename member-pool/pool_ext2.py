"""Append dariushafshar GPU members (fold AUCs verified against manifest) to the pool."""
import json
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load
E, P = ROOT / "external" / "dariushafshar_s6e11-gpu-oof-members", ROOT / "pool"
_, y, _ = load(); yv = y.values
ours = np.zeros(len(yv), int)
for k, (a, v) in enumerate(folds(y)):
    ours[v] = k
M = pd.read_csv(E / "manifest.csv")
info = json.load(open(P / "pool_names.json"))
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
newO, newT = [], []
for _, r in M.iterrows():
    o = np.load(E / f"oof_{r.member}.npy", allow_pickle=False).astype(float)
    t = np.load(E / f"test_{r.member}.npy", allow_pickle=False).astype(float)
    fa = [roc_auc_score(yv[ours == k], o[ours == k]) for k in range(5)]
    ok = max(abs(fa[k] - r[f"fold{k}_auc"]) for k in range(5)) < 2e-5 and t.shape == (299984,)
    print(r.member, "folds", "OK" if ok else "MISMATCH", np.round(fa, 5))
    if ok and "dh:" + r.member not in info:
        info["dh:" + r.member] = roc_auc_score(yv, o); newO.append(L(o)); newT.append(L(t))
if newO:
    O = np.load(P / "pool_oof.npy"); np.save(P / "pool_oof.npy", np.hstack([O, np.column_stack(newO).astype(np.float32)])); del O
    T = np.load(P / "pool_test.npy"); np.save(P / "pool_test.npy", np.hstack([T, np.column_stack(newT).astype(np.float32)]))
    json.dump(info, open(P / "pool_names.json", "w"), indent=0)
print("pool size", len(info))
