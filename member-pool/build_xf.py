import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, folds, load
E, P = ROOT / "external/xiffly_s6e11-eleven-models-oof-0-951227", ROOT / "pool"; _, y, _ = load(); yv = y.values; L = lambda v: logit((rankdata(v) - .5) / len(v)).astype(np.float32)
fo = np.zeros(len(yv), int)
for k, (a, v) in enumerate(folds(y)): fo[v] = k
O, T = {}, {}
for d in sorted((E / "models").iterdir()):
    z = np.load(d / "predictions.npz", allow_pickle=False); ks = {k: z[k].shape for k in z.files}
    if not O: print(ks)
    o = next((z[k] for k in z.files if "oof" in k.lower()), None); t = next((z[k] for k in z.files if "test" in k.lower()), None)
    f = next((z[k] for k in z.files if "fold" in k.lower() and z[k].shape[:1] == (len(yv),)), None)
    if o is None or t is None: print("skip", d.name, ks); continue
    o, t = np.asarray(o, float).reshape(len(yv), -1).mean(1), np.asarray(t, float); t = t.reshape(299984, -1).mean(1) if t.shape[0] == 299984 else t.reshape(-1, 299984).mean(0)
    print(d.name, round(roc_auc_score(yv, o), 5), "folds", None if f is None else (len(np.unique(f)), "ours" if (f == fo).all() else "different")); O["xf:" + d.name] = L(o); T["xf:" + d.name] = L(t)
np.savez(P / "extra_xf.npz", names=np.array(list(O)), oof=np.column_stack(list(O.values())), test=np.column_stack(list(T.values())))
