"""Build one pool of (OOF, test) predictions: public OOF banks (SKF42 folds, checked where the bank ships fold ids; the
sadamtorres v6_gb_lgb / v6_gb_xgb members turned out to be 10-fold, see README) + our own models. Each member is converted to logit(rank fraction) separately on train and on test.
Writes pool_oof.npy / pool_test.npy / pool_names.json in work/pool/."""

import json

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import OUT, ROOT, load

E = ROOT / "external"
P = ROOT / "pool"
P.mkdir(exist_ok=True)
_, y, _ = load()
NTR, NTE = len(y), 299984
members = {}


def add(name, oof, test):
    oof, test = np.asarray(oof, float).ravel(), np.asarray(test, float).ravel()
    if oof.shape[0] != NTR or test.shape[0] != NTE or np.isnan(oof).any() or np.isnan(test).any():
        print(f"  skip {name}: shapes {oof.shape} {test.shape} nan={np.isnan(oof).any() or np.isnan(test).any()}")
        return
    auc = roc_auc_score(y, oof)
    if auc < 0.93:
        print(f"  skip {name}: auc {auc:.4f}")
        return
    members[name] = (oof, test, auc)


# goodpjw2008 oof bank (70)
d = E / "goodpjw2008_s6e11-oof-bank"
for f in sorted(d.rglob("oof_*.npy")):
    t = f.with_name(f.name.replace("oof_", "test_", 1))
    if t.exists():
        add("gp:" + f.stem[4:], np.load(f), np.load(t))
# fraud-series artifacts: *_oof + *_full (refit test) when not already in the bank
d = E / "goodpjw2008_s6e11-fraud-series-artifacts"
for f in sorted(d.rglob("*_oof.npy")):
    base = f.stem[:-4]
    for suf in ("_full.npy", "_test.npy"):
        t = f.with_name(base + suf)
        if t.exists() and "gp:" + base not in members:
            add("gpa:" + base, np.load(f), np.load(t))
            break
# language models
d = E / "goodpjw2008_s6e11-compact-lm-seed7"
add("lm:lm7", np.load(next(d.rglob("lm7_oof_5fold.npy"))), np.load(next(d.rglob("lm7_test_5fold.npy"))))
add("lm:megalm181c", np.load(next(d.rglob("megalm_oof_sha181c.npy"))), np.load(next(d.rglob("megalm_test_sha3168.npy"))))
d = E / "goodpjw2008_s6e11-target-first-gpt2-seed-2026"
add("lm:gpt2_s2026", np.load(next(d.rglob("gpt2_s2026_oof_5fold.npy"))), np.load(next(d.rglob("gpt2_s2026_test_5fold.npy"))))
d = E / "megayak_s6e11-target-first-lm"
add("lm:megayak", np.load(next(d.rglob("lm_oof.npy"))), np.load(next(d.rglob("lm_test.npy"))))
d = E / "masayakawamata_s6e11-gpt2-target-first-oof"
add("lm:masaya_gpt2", np.load(next(d.rglob("oof.npy"))), np.load(next(d.rglob("test.npy"))))
# mathsonchain 17 singles
d = E / "mathsonchain_s6e11-fraud-oof-test-17-single-models"
for f in sorted(d.rglob("oof_*.npy")):
    add("ms:" + f.stem[4:], np.load(f), np.load(f.with_name(f.name.replace("oof_", "test_", 1))))
# amanatar bundle (skip anchors and the fold-0-only gpt2 test)
z = np.load(next((E / "amanatar_s6e11-rank1-q17-meta-bundle").rglob("*.npz")), allow_pickle=True)
for n in z["stream_names"]:
    n = str(n)
    if n in ("gpt2_seed2026", "megayak_5f_lm", "masaya_gpt2", "lm7_5fold", "gb_bag5", "gbn_bag5_w512"):
        continue  # duplicates of members loaded above
    add("am:" + n, z[f"oof_{n}"], z[f"test_{n}"])
# busyaprime 52 + TabM
d = E / "busyaprime_s6e11-33-own-members"
man = pd.read_csv(next(d.rglob("manifest.csv")))
O, T = np.load(next(d.rglob("oof.npy"))), np.load(next(d.rglob("test.npy")))
for j, n in enumerate(man["name"]):
    add("bp:" + n, O[:, j], T[:, j])
add("bp:tabm", np.load(next(d.rglob("tabm_oof.npy"))), np.load(next(d.rglob("tabm_test.npy"))))
# ---------------- second wave of public banks ----------------
from common import folds as _folds
from scipy.special import logsumexp

_ours = np.zeros(NTR, int)
for _k, (_a, _v) in enumerate(_folds(y)):
    _ours[_v] = _k


def same_folds(f, label):
    ok = (pd.crosstab(np.asarray(f), _ours).values.max(1) == np.bincount(_ours)).all()
    print(f"  folds {label}: {'OK' if ok else 'MISMATCH (skipped)'}")
    return ok


g1 = lambda pat: next(E.glob(pat))
csvp = lambda p: pd.read_csv(p).iloc[:, -1].values
# Weni BPE pack
for f in sorted(g1("wenimohamed_*").glob("oof_weni_*.npy")):
    add("wn:" + f.stem[9:], np.load(f), np.load(f.with_name(f.name.replace("oof_", "test_", 1))))
# sadamtorres pairs (skip the 10-fold glm)
for f in sorted(g1("sadamtorres_*").glob("pair_oof_*.csv")):
    if "glm10" not in f.name:
        add("sd:" + f.stem[9:], csvp(f), csvp(f.with_name(f.name.replace("pair_oof_", "pair_test_"))))
# queyrusi digit CNN
z = np.load(g1("queyrusi_*") / "predictions.npz")
if (z["ids_train"] == np.arange(NTR)).all() and same_folds(z["folds"], "queyrusi"):
    add("qc:digitcnn", z["oof"], z["test"])
# megayak RealMLP member
d = g1("megayak_s6e11-realmlp-member")
for n in ("mlp", "mlp4"):
    add("my:" + n, np.load(d / f"{n}_oof.npy"), np.load(d / f"{n}_test.npy"))
# wguesdon tree ensembles (seed-averaged OOF, fold-averaged test); skip the reference stack
d = g1("wguesdon_*")
if same_folds(pd.read_csv(d / "folds.csv").fold.values, "wguesdon"):
    for f in sorted(d.glob("*.npz")):
        if f.stem == "oof_stack_reference":
            continue
        z = np.load(f)
        oo = z["seed_oof"].mean(1) if "seed_oof" in z.files else z["oof"]
        tt = z["fold_test"].mean(0) if "fold_test" in z.files else z["test"]
        add("wg:" + f.stem, oo, tt)
# masayakawamata TabPack
d = g1("masayakawamata_s6e11-tabpack*")
o = pd.read_csv(d / "oof_tabpack.csv")
if same_folds(o.fold.values, "tabpack"):
    add("ma:tabpack", o.is_fraud.values, pd.read_csv(d / "test_tabpack.csv").is_fraud.values)
# alexchilton own members
d = g1("alexchilton_*")
for h, meta in json.load(open(d / "oof_manifest.json")).items():
    if (d / f"oof_{h}.npy").exists() and (d / f"test_{h}.npy").exists():
        add("ac:" + meta["name"].replace(" ", "_"), np.load(d / f"oof_{h}.npy"), np.load(d / f"test_{h}.npy"))
# malyshevdanil pool bank (32; duplicates are removed later by correlation)
d = g1("malyshevdanil_*")
z = np.load(d / "pool_bank.npz")
for j, n in enumerate(json.load(open(d / "pool_manifest.json"))["names"]):
    add("mp:" + n, z["oof"][:, j], z["test"][:, j])
# Davut: oof bank + xgb-glm bag
d = E / "k_davutkursun_s6e11-what-worked-what-didn-t-lb-0-9526" / "artifacts"
o, t = pd.read_csv(d / "oof_bank.csv"), pd.read_csv(d / "test_bank.csv")
if same_folds(o.fold.values, "davut bank"):
    for c in o.columns:
        if c not in ("id", "fold") and not c.startswith("fused") and c in t.columns:
            add("dk:" + c, o[c].values, t[c].values)
d = E / "k_davutkursun_s6e11-one-xgboost-no-public-files-lb-0-9514"
o = pd.read_csv(d / "oof_xgb_glm_bag.csv")
if same_folds(o.fold.values, "davut xgbglm"):
    add("dk:xgb_glm_bag1", o.pred.values, pd.read_csv(d / "test_xgb_glm_bag.csv").iloc[:, -1].values)
# lazyyeou / nilanjan prediction folders (bags and singles, not per-seed files)
for kname, tag in (("k_lazyyeou_*", "lz"), ("k_nilanjansaha123_*", "nj")):
    d = g1(kname)
    if (d / "folds.csv").exists() and not same_folds(pd.read_csv(d / "folds.csv").fold.values, tag):
        continue
    for f in sorted((d / "preds").glob("*_oof.npy")):
        if "__s" not in f.name and f.with_name(f.name.replace("_oof", "_full")).exists():
            add(f"{tag}:" + f.stem[:-4], np.load(f), np.load(f.with_name(f.name.replace("_oof", "_full"))))
# megayak shallow-tree stack kernel members
d = g1("k_megayak_*")
for f in sorted(d.glob("oof_*.npy")):
    add("mk:" + f.stem[4:], np.load(f), np.load(d / f"test_{f.stem[4:]}.npy"))
# yekenot RealMLPs
for kname, tag in (("k_yekenot_ps-s6-e11-realmlp-pytabkit", "rm:pytabkit"), ("k_yekenot_ps-s6-e11-realmlp-pytorch", "rm:pytorch")):
    d = E / kname
    add(tag, csvp(d / "oof_preds.csv"), csvp(d / "submission.csv"))
# sameershaikh27 digit CNN (5 folds per its log)
d = g1("k_sameershaikh27_*")
add("sc:dcnn_bag", np.load(d / "dcnn_bag_oof.npy"), np.load(d / "dcnn_bag_full.npy"))
# TPU GPT-2 storytellers: log-odds = logsumexp_orders(fraud) - logsumexp_orders(legit)
for kname, tag in (("k_mojjeed_*", "lm:tpu_gpt2"), ("k_davutkursun_s6e11-gpt-2-storyteller*", "lm:tpu_gpt2_s2027")):
    d = g1(kname) / "parts"
    oo, tt = np.full(NTR, np.nan), np.zeros(NTE)
    for k in range(5):
        s, vi = np.load(d / f"gpt2tf_f{k}_oof_scores.npy"), np.load(d / f"gpt2tf_f{k}_val_idx.npy")
        oo[vi] = logsumexp(s[..., 1], 1) - logsumexp(s[..., 0], 1)
        st = np.load(d / f"gpt2tf_f{k}_test_scores.npy")
        tt += (logsumexp(st[..., 1], 1) - logsumexp(st[..., 0], 1)) / 5
    add(tag, oo, tt)

# our own models
for f in sorted(OUT.glob("*_oof.npy")):
    n = f.stem[:-4]
    if n.startswith(("nn_v1", "nn_v2", "stack", "blend")):
        continue
    add("me:" + n, np.load(f), np.load(OUT / f"{n}_test.npy"))

names = sorted(members)
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
np.save(P / "pool_oof.npy", np.column_stack([L(members[n][0]) for n in names]).astype(np.float32))
np.save(P / "pool_test.npy", np.column_stack([L(members[n][1]) for n in names]).astype(np.float32))
json.dump({n: members[n][2] for n in names}, open(P / "pool_names.json", "w"), indent=0)
fam = pd.Series([n.split(":")[0] for n in names]).value_counts().to_dict()
print(len(names), "members", fam)
for n in sorted(names, key=lambda n: -members[n][2])[:12]:
    print(f"  {n:40s} {members[n][2]:.5f}")
