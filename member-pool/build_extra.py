"""Members left out so far, as a separate block (not appended to the pool): many-fold models and others. python -I build_extra.py <dir>"""
import sys, glob, os
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, load
E, P = ROOT / "external", ROOT / "pool"; _, y, _ = load(); yv = y.values; L = lambda v: logit((rankdata(v) - .5) / len(v)).astype(np.float32)
O, T = {}, {}
def put(n, o, t):
    o, t = np.asarray(o, float).ravel(), np.asarray(t, float).ravel()
    if len(o) == len(yv) and len(t) == 299984 and np.isfinite(o).all() and np.isfinite(t).all(): O[n], T[n] = L(o), L(t); print(n, round(roc_auc_score(yv, o), 5))
    else: print("skip", n, o.shape, t.shape)
d = next(E.glob("sadamtorres_*")); rd = lambda f: pd.read_csv(f).iloc[:, -1].values
put("sd:v6_glm10", rd(d / "pair_oof_v6_glm10.csv"), rd(d / "pair_test_v6_glm10.csv"))
d = E / "sametsssx_s6e11-own-oof-members"
for n in ("10f_nested_bm_lgb_full51", "10f_rich_glm_full51"): put("ss:" + n, np.load(d / f"oof_{n}.npy", allow_pickle=False), np.load(d / f"test_{n}.npy", allow_pickle=False))
d = E / "k_davutkursun_s6e11-tfms-on-2xt4-do-they-add-to-the-stack/oof_full"
for f in sorted(d.glob("*oof*.npy")):
    t = [p for p in (d / f.name.replace("oof", "test"),) if p.exists()]
    if t: put("tfm:" + f.stem, np.load(f, allow_pickle=False), np.load(t[0], allow_pickle=False))
d = E / "xiffly_s6e11-eleven-models-oof-0-951227"
for f in sorted(d.rglob("*oof*.npy")):
    t = f.with_name(f.name.replace("oof", "test"))
    if t.exists(): put("xf:" + f.stem, np.load(f, allow_pickle=False), np.load(t, allow_pickle=False))
for f in sorted(d.rglob("*.csv"))[:4]: print("csv", f.name, list(pd.read_csv(f, nrows=1).columns)[:16])
for f in sorted(d.rglob("*.parquet"))[:4]: print("pq", f.name, list(pd.read_parquet(f).columns)[:16])
for t in ("a20",): z = np.load(ROOT / f"preds/glmmK_{t}.npz"); put("me:glmmK_" + t, z["oof"], z["refit"])
np.savez(P / "extra_block.npz", names=np.array(list(O)), oof=np.column_stack(list(O.values())), test=np.column_stack(list(T.values())))
