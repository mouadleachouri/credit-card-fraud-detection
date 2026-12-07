"""Blend OOF predictions: greedy hill-climbing on rank-averaged OOFs (with replacement).
Usage: python blend.py [name1 name2 ...]  (default: all in preds/)"""

import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import OUT, folds, load

_, y, _ = load()
names = sys.argv[1:] or sorted(p.name[:-8] for p in OUT.glob("*_oof.npy"))
R = {n: rankdata(np.load(OUT / f"{n}_oof.npy")) / len(y) for n in names}
T = {n: rankdata(np.load(OUT / f"{n}_test.npy")) for n in names}
for n in names:
    print(f"{n:28s} {roc_auc_score(y, R[n]):.6f}")

# greedy forward selection with replacement
weights = {n: 0 for n in names}
cur = np.zeros(len(y))
best = 0
for step in range(30):
    cand = [(roc_auc_score(y, cur + R[n]), n) for n in names]
    s, n = max(cand)
    if s <= best + 1e-6:
        break
    best, cur = s, cur + R[n]
    weights[n] += 1
    print(f"step {step}: +{n} -> {s:.6f}")
w = {n: c for n, c in weights.items() if c}
print("weights:", w, "blend OOF AUC:", round(best, 6))

# per-fold AUC of the blend, to see the spread
print("per-fold:", [round(roc_auc_score(y.iloc[v], cur[v]), 5) for _, v in folds(y)])
np.save(OUT / "blend_test_rank.npy", sum(c * T[n] for n, c in w.items()) / sum(w.values()))
