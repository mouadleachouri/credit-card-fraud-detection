"""Level-2 stacking: logistic regression on logits of OOF predictions, evaluated with its own CV
(different fold seed than level 1), so the reported AUC is honest. Writes preds/stack_test.npy.
Usage: python stack.py [name1 name2 ...]"""

import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import OUT, load

_, y, _ = load()
names = sys.argv[1:] or sorted(p.name[:-8] for p in OUT.glob("*_oof.npy")
                               if not p.name.startswith(("nn_v1", "nn_v2", "stack")))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
A = np.column_stack([lg(np.load(OUT / f"{n}_oof.npy")) for n in names])
T = np.column_stack([lg(np.load(OUT / f"{n}_test.npy")) for n in names])

for C in [0.001, 0.01, 0.1, 1.0]:
    oof = np.zeros(len(y))
    for a, v in StratifiedKFold(5, shuffle=True, random_state=7).split(A, y):
        m = LogisticRegression(C=C, max_iter=2000).fit(A[a], y.iloc[a])
        oof[v] = m.decision_function(A[v])
    print(f"C={C}: stack OOF AUC = {roc_auc_score(y, oof):.6f}")

m = LogisticRegression(C=0.01, max_iter=2000).fit(A, y)
for n, w in sorted(zip(names, m.coef_[0]), key=lambda t: -abs(t[1])):
    print(f"  {n:24s} {w:+.3f}")
np.save(OUT / "stack_test_score.npy", m.decision_function(T))
