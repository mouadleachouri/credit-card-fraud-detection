import sys, itertools
sys.path.insert(0, sys.argv[1])
import numpy as np
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load
import fl_d
_, y, _ = load(); yv = y.values; fl_d.yv = yv
z = np.load(ROOT / "pool/stacks_all.npz"); K = list(z["names"]); O = {k: z["oof"][:, i] for i, k in enumerate(K)}; T = {k: z["test"][:, i] for i, k in enumerate(K)}
b, tb = O["v12"], T["v12"]
C = {"v12clean": {"v12clean": 1}, "clean+davut": {"v12clean": .6, "davut": .4}, "clean+dhan": {"v12clean": .6, "dhan": .4}, "clean+davut+dhan": {"v12clean": .5, "davut": .25, "dhan": .25}, "clean+davut+dhan+sameer": {"v12clean": .4, "davut": .25, "dhan": .2, "sameer": .15},
     "clean+davut+dhan+sameer+dariush": {"v12clean": .4, "davut": .2, "dhan": .15, "sameer": .15, "dariush": .1}, "davut+dhan": {"davut": .5, "dhan": .5}, "v12+davut+dhan": {"v12": .6, "davut": .2, "dhan": .2}, "v12+clean": {"v12": .5, "v12clean": .5}}
for n, w in C.items():
    o, t = sum(a * O[k] for k, a in w.items()), sum(a * T[k] for k, a in w.items()); d, zz = fl_d.delong(b, o)
    print(f"{n:34s} AUC {roc_auc_score(yv, o):.6f} vs v12 {d:+.6f} z={zz:+.2f} | (1-corr with v12)x1e4 OOF {(1-np.corrcoef(b,o)[0,1])*1e4:.1f} test {(1-np.corrcoef(tb,t)[0,1])*1e4:.1f}")
