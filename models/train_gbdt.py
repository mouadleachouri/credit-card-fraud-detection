"""5-fold CV for a GBDT model. Usage: python train_gbdt.py <lgb|xgb|cat> <raw|fe> [name] [json_params]"""

import json
import sys
import time

import numpy as np

from common import CAT_COLS, add_features, cat_codes, folds, load, save

model, fs = sys.argv[1], sys.argv[2]
name = sys.argv[3] if len(sys.argv) > 3 else f"{model}_{fs}"
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}

X, y, is_tr = load()
X = X.drop(columns=["id"])
if fs == "fe":
    X = add_features(X)
X = cat_codes(X)
Xtr, Xte = X[is_tr].reset_index(drop=True), X[~is_tr].reset_index(drop=True)
print(name, Xtr.shape)

oof = np.zeros(len(Xtr))
test = np.zeros(len(Xte))
t0 = time.time()
for k, (tri, vai) in enumerate(folds(y)):
    Xa, ya, Xv, yv = Xtr.iloc[tri], y.iloc[tri], Xtr.iloc[vai], y.iloc[vai]
    if model == "lgb":
        import lightgbm as lgb

        p = dict(
            objective="binary", metric="auc", learning_rate=0.02, num_leaves=31,
            min_child_samples=100, feature_fraction=0.5, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=5.0, cat_smooth=20, max_cat_to_onehot=16,
            verbose=-1, n_jobs=-1, seed=k,
        )
        p.update(extra)
        m = lgb.train(
            p, lgb.Dataset(Xa, ya), 20000, valid_sets=[lgb.Dataset(Xv, yv)],
            callbacks=[lgb.early_stopping(300, verbose=False)],
        )
        pv, pt, it = m.predict(Xv), m.predict(Xte), m.best_iteration
    elif model == "xgb":
        import xgboost as xgb

        p = dict(
            objective="binary:logistic", eval_metric="auc", learning_rate=0.02,
            max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.5,
            reg_lambda=5.0, tree_method="hist", device="cuda", max_cat_to_onehot=16,
            seed=k,
        )
        p.update(extra)
        da = xgb.DMatrix(Xa, ya, enable_categorical=True)
        dv = xgb.DMatrix(Xv, yv, enable_categorical=True)
        m = xgb.train(p, da, 20000, evals=[(dv, "v")], early_stopping_rounds=300, verbose_eval=False)
        rng = (0, m.best_iteration + 1)
        pv = m.predict(dv, iteration_range=rng)
        pt = m.predict(xgb.DMatrix(Xte, enable_categorical=True), iteration_range=rng)
        it = m.best_iteration
    elif model == "cat":
        from catboost import CatBoostClassifier, Pool

        cats = [c for c in CAT_COLS if c in Xa.columns]
        nac = extra.pop("num_as_cat", []) if k == 0 else nac
        def conv(d):
            d = d.assign(**{f"{c}_c": d[c].astype(str) for c in nac})
            return d.assign(**{c: d[c].astype(str) for c in cats})
        cats = cats + [f"{c}_c" for c in nac]
        p = dict(
            iterations=20000, learning_rate=0.05, depth=6, l2_leaf_reg=5,
            eval_metric="AUC", task_type="GPU", od_type="Iter", od_wait=300,
            random_seed=k, verbose=0, border_count=254,
        )
        p.update(extra)
        m = CatBoostClassifier(**p)
        m.fit(Pool(conv(Xa), ya, cat_features=cats), eval_set=Pool(conv(Xv), yv, cat_features=cats),
              use_best_model=True)
        pv = m.predict_proba(conv(Xv))[:, 1]
        pt = m.predict_proba(conv(Xte))[:, 1]
        it = m.get_best_iteration()
    oof[vai] = pv
    test += pt / 5
    from sklearn.metrics import roc_auc_score

    print(f"  fold {k}: auc={roc_auc_score(yv, pv):.5f} iters={it} t={time.time()-t0:.0f}s", flush=True)

save(name, oof, test, y)
