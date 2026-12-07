"""hour x weekday (and controls: other small pairs, random keys) as fully nested target encodings on the v12 set, CONFIRM seeds."""
import torch, pandas as pd, itertools
from fastlab import *
from fl_d import delong, avg
from common import DATA
pr = lambda Z, b: Z @ b[:-1].float() + b[-1].float()
Xa, na, aa = members(ex=("me:mlpte_s3", "dh:", "am:megayak_shallow_tree"))
E = np.load(P / "extra_block.npz"); e = E["oof"][:, list(E["names"]).index("sd:v6_glm10")]; auc = np.r_[aa, roc_auc_score(yv, e)]
X = torch.tensor(np.column_stack([Xa, std(e[:, None])]), device=dev); d = X.shape[1]; pe = torch.exp(300 * (torch.tensor(auc.max() - auc, device=dev) - .00254))
raw = pd.read_csv(DATA / "train.csv", usecols=["time_of_day_hour", "day_of_week", "txn_count_last_24h", "customer_age", "card_age_months", "merchant_category", "channel", "device_type"])
def key(*c): k = pd.factorize(pd.MultiIndex.from_frame(raw[list(c)]))[0]; return torch.tensor(k, device=dev), int(k.max()) + 1
def te(kk, a, v, sm=20.):
    k, card = kk; out = torch.empty(len(X), device=dev); g = torch.Generator(device=dev).manual_seed(0); f = torch.randint(0, 5, (len(a),), device=dev, generator=g); p0 = Y[a].mean()
    N = torch.bincount(k[a], minlength=card).float(); S = torch.bincount(k[a], weights=Y[a], minlength=card).float()
    for q in range(5):
        i = a[f == q]; n = N - torch.bincount(k[i], minlength=card); s = S - torch.bincount(k[i], weights=Y[i], minlength=card); out[i] = torch.logit(((s + sm * p0) / (n + sm))[k[i]])
    out[v] = torch.logit(((S + sm * p0) / (N + sm))[k[v]]); return (out - out[a].mean()) / out[a].std()
def m(kk):
    def h(a, v):
        if kk is None: return pr(X[v], newton(X[a], Y[a], .02, pe))
        t = te(kk, a, v)[:, None]; return pr(torch.cat([X[v], t[v]], 1), newton(torch.cat([X[a], t[a]], 1), Y[a], .02, torch.cat([pe, torch.ones(1, device=dev, dtype=torch.float64)])))
    return h
g = torch.Generator(device=dev).manual_seed(11)
F = {"v12": m(None), "hour x dow": m(key("time_of_day_hour", "day_of_week")), "hour": m(key("time_of_day_hour")), "age x cardage": m(key("customer_age", "card_age_months")), "cat x hour": m(key("merchant_category", "time_of_day_hour")), "chan x hour": m(key("channel", "time_of_day_hour")), "rnd168": m((torch.randint(0, 168, (len(X),), device=dev, generator=g), 168)), "rnd168b": m((torch.randint(0, 168, (len(X),), device=dev, generator=g), 168))}
r, o = nested(F, seeds=CONFIRM[:3], verbose=False)
for k in F:
    if k != "v12": print(k, "diff %+.6f z=%.2f" % delong(avg(o["v12"]), avg(o[k])))
