"""Train diverse GBDT models (LightGBM, XGBoost, CatBoost, Two-Stage LightGBM) on 5 held-out station+hull folds.

Evaluates every model across 5 benchmarks:
  1. Primary 5-fold held-out OOF RMSE (sim_v2: overall, per-station, per-regime)
  2. Real SA unmodified windows (y=0 false-positive RMSE, strictly held-out fold)
  3. Heavy downward-dropout stress test
  4. Smooth whole-window CPA passage stress test
  5. v9 stitched-clip passage stress test
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("VESSEL_WORK", os.path.join(BASE, "work"))
CACHE = os.path.join(WORK, "cache")
MODELS_DIR = os.path.join(WORK, "models_v2")
PREDS_DIR = os.path.join(WORK, "preds_v2")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PREDS_DIR, exist_ok=True)

FOLD_OF = {1: 0, 5: 1, 9: 1, 10: 2, 13: 2, 2: 3, 6: 3, 3: 4, 4: 4, 7: 4}


def load_fold_features(npz_obj, k):
    return np.hstack([npz_obj["F_base"], npz_obj["F_dict_folds"][k]])


def rmse(p, y, mask=None):
    if mask is not None:
        p, y = p[mask], y[mask]
    return float(np.sqrt(np.mean((p - y) ** 2)))


def eval_stress(models, label_idx=1, model_type="lgb"):
    out = {}
    # 1. Real SA zeros (each station scored strictly by its held-out fold k!)
    sa = np.load(os.path.join(CACHE, "stress_real_sa.npz"))
    sa_site = sa["site"]
    p_sa = np.zeros(len(sa_site), dtype=np.float64)
    for k in range(5):
        m_k = np.array([FOLD_OF[int(s)] == k for s in sa_site])
        Fk = load_fold_features(sa, k)[m_k]
        p_sa[m_k] = _pred_one(models[k], Fk, model_type)
    out["str_real_sa_rmse"] = rmse(p_sa, sa["y"])
    out["str_real_sa_gt02"] = float((p_sa > 0.2).mean())

    # 2..4. Synthetic stress suites (evaluated on held-out station & hull split!)
    for tag, fname in [("dropout", "stress_dropout.npz"), ("smooth", "stress_smooth.npz"), ("v9", "stress_v9.npz")]:
        D = np.load(os.path.join(CACHE, fname))
        y = D["yall"][:, label_idx]
        site = D["site"]
        src = D["src"]
        fold = np.array([FOLD_OF[int(s)] for s in site])
        p = np.full(len(y), np.nan)
        for k in range(5):
            ref_k = (src >= 0) & (src % 5 == k)
            va = (fold == k) & ((src < 0) | ref_k)
            Fk = load_fold_features(D, k)[va]
            p[va] = _pred_one(models[k], Fk, model_type)
        ev = np.isfinite(p)
        out[f"str_{tag}_rmse"] = rmse(p, y, ev)
        out[f"str_{tag}_score"] = 1.0 - out[f"str_{tag}_rmse"]
    return out


def _pred_one(m, X, model_type):
    if model_type == "lgb":
        return np.clip(m.predict(X, num_iteration=m.best_iteration), 0.0, 1.0)
    if model_type == "xgb":
        import xgboost as xgb
        return np.clip(m.predict(xgb.DMatrix(X), iteration_range=(0, m.best_iteration + 1)), 0.0, 1.0)
    if model_type == "cat":
        return np.clip(m.predict(X), 0.0, 1.0)
    if model_type == "lgb_2stage":
        clf, reg = m
        p_pos = clf.predict(X, num_iteration=clf.best_iteration)
        y_pos = np.clip(reg.predict(X, num_iteration=reg.best_iteration), 0.0, 1.0)
        return np.clip(p_pos * y_pos, 0.0, 1.0)
    raise ValueError(model_type)


def train_family(model_type, target_label="minute", tag=None, seed=42):
    tag = tag or f"{model_type}_{target_label}_v2"
    li = vn.LABELS.index(target_label)
    t0 = time.time()
    D = np.load(os.path.join(CACHE, "syn_v2_200k.npz"))
    y = D["yall"][:, li]
    site = D["site"]
    src = D["src"]
    reg_id = D["reg_id"]
    fold = np.array([FOLD_OF[int(s)] for s in site])
    names = list(D["names_base"]) + list(D["names_dict"])
    F_base_all = D["F_base"]
    F_dict_all = D["F_dict_folds"]

    T = np.load(os.path.join(CACHE, "test_features_v2.npz"))
    TF_base = T["F_base"]
    TF_dict = T["F_dict_folds"]

    oof = np.full(len(y), np.nan, dtype=np.float64)
    test_preds = []
    models = []

    print(f"\n=== Training {tag} ({model_type}, label={target_label}) on {len(y)} windows, {len(names)} features ===", flush=True)
    for k in range(5):
        tf = time.time()
        ref_k = (src >= 0) & (src % 5 == k)
        tr = (fold != k) & (~ref_k)
        va = (fold == k) & ((src < 0) | ref_k)
        Fk = np.hstack([F_base_all, F_dict_all[k]])
        Xtr, ytr = Fk[tr], y[tr]
        Xva, yva = Fk[va], y[va]
        FTk = np.hstack([TF_base, TF_dict[k]])

        if model_type == "lgb":
            import lightgbm as lgb
            params = dict(
                objective="regression", metric="rmse", learning_rate=0.04,
                num_leaves=127, min_data_in_leaf=60, feature_fraction=0.55,
                bagging_fraction=0.80, bagging_freq=1, lambda_l2=2.0, lambda_l1=0.5,
                verbose=-1, num_threads=16, seed=seed + k,
            )
            dtr = lgb.Dataset(Xtr, ytr)
            dva = lgb.Dataset(Xva, yva, reference=dtr)
            m = lgb.train(params, dtr, 4000, valid_sets=[dva], callbacks=[lgb.early_stopping(120, verbose=False)])
            m.save_model(os.path.join(MODELS_DIR, f"{tag}_f{k}.txt"), num_iteration=m.best_iteration)
            best_it = m.best_iteration

        elif model_type == "lgb_et":
            import lightgbm as lgb
            params = dict(
                objective="regression", metric="rmse", learning_rate=0.06,
                num_leaves=127, min_data_in_leaf=50, feature_fraction=0.45,
                bagging_fraction=0.85, bagging_freq=1, lambda_l2=3.0, extra_trees=True,
                max_bin=127, verbose=-1, num_threads=16, seed=seed + 100 + k,
            )
            dtr = lgb.Dataset(Xtr, ytr)
            dva = lgb.Dataset(Xva, yva, reference=dtr)
            m = lgb.train(params, dtr, 3200, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            m.save_model(os.path.join(MODELS_DIR, f"{tag}_f{k}.txt"), num_iteration=m.best_iteration)
            best_it = m.best_iteration

        elif model_type == "lgb_2stage":
            import lightgbm as lgb
            ytr_bin = (ytr > 0).astype(np.float32)
            yva_bin = (yva > 0).astype(np.float32)
            p_cls = dict(
                objective="binary", metric="binary_logloss", learning_rate=0.04,
                num_leaves=95, min_data_in_leaf=60, feature_fraction=0.55,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
                verbose=-1, num_threads=16, seed=seed + 200 + k,
            )
            clf = lgb.train(
                p_cls, lgb.Dataset(Xtr, ytr_bin), 3000,
                valid_sets=[lgb.Dataset(Xva, yva_bin)],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            pos_tr = ytr > 0
            pos_va = yva > 0
            p_reg = dict(
                objective="regression", metric="rmse", learning_rate=0.04,
                num_leaves=127, min_data_in_leaf=50, feature_fraction=0.55,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
                verbose=-1, num_threads=16, seed=seed + 300 + k,
            )
            reg = lgb.train(
                p_reg, lgb.Dataset(Xtr[pos_tr], ytr[pos_tr]), 3500,
                valid_sets=[lgb.Dataset(Xva[pos_va], yva[pos_va])],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            clf.save_model(os.path.join(MODELS_DIR, f"{tag}_clf_f{k}.txt"), num_iteration=clf.best_iteration)
            reg.save_model(os.path.join(MODELS_DIR, f"{tag}_reg_f{k}.txt"), num_iteration=reg.best_iteration)
            m = (clf, reg)
            best_it = f"{clf.best_iteration}/{reg.best_iteration}"

        elif model_type == "xgb":
            import xgboost as xgb
            params = dict(
                objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
                learning_rate=0.055, max_depth=7, min_child_weight=50,
                subsample=0.80, colsample_bytree=0.50, reg_lambda=3.0, reg_alpha=0.5,
                nthread=16, seed=seed + k,
            )
            dtr = xgb.DMatrix(Xtr, label=ytr)
            dva = xgb.DMatrix(Xva, label=yva)
            m = xgb.train(params, dtr, num_boost_round=3200, evals=[(dva, "val")],
                          early_stopping_rounds=100, verbose_eval=False)
            m.save_model(os.path.join(MODELS_DIR, f"{tag}_f{k}.json"))
            best_it = m.best_iteration

        elif model_type == "cat":
            from catboost import CatBoostRegressor
            m = CatBoostRegressor(
                iterations=3000, learning_rate=0.07, depth=6, l2_leaf_reg=6.0,
                loss_function="RMSE", eval_metric="RMSE", random_seed=seed + k,
                thread_count=16, early_stopping_rounds=120, verbose=False,
            )
            m.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
            m.save_model(os.path.join(MODELS_DIR, f"{tag}_f{k}.cbm"))
            best_it = m.get_best_iteration()

        else:
            raise ValueError(model_type)

        p_va = _pred_one(m, Xva, "lgb_2stage" if model_type == "lgb_2stage" else ("lgb" if model_type == "lgb_et" else model_type))
        oof[va] = p_va
        models.append(m)
        pt_k = _pred_one(m, FTk, "lgb_2stage" if model_type == "lgb_2stage" else ("lgb" if model_type == "lgb_et" else model_type))
        test_preds.append(pt_k)
        print(f"  fold {k} n_tr={tr.sum()} n_va={va.sum()} best_it={best_it} RMSE={rmse(p_va, yva):.5f} ({time.time()-tf:.1f}s)", flush=True)

    ev = np.isfinite(oof)
    res = {
        "tag": tag,
        "oof_rmse": rmse(oof, y, ev),
        "oof_score": 1.0 - rmse(oof, y, ev),
        "const01_rmse": rmse(np.full_like(y, 0.1), y, ev),
        "zero_rmse": rmse(oof, y, ev & (reg_id == -1)),
        "bell_rmse": rmse(oof, y, ev & (reg_id == 0)),
        "stitch_rmse": rmse(oof, y, ev & (reg_id == 1)),
        "smooth_rmse": rmse(oof, y, ev & (reg_id == 2)),
    }
    eval_type = "lgb_2stage" if model_type == "lgb_2stage" else ("lgb" if model_type == "lgb_et" else model_type)
    stress = eval_stress(models, label_idx=li, model_type=eval_type)
    res.update(stress)

    pt = np.mean(test_preds, axis=0)
    res["test_mean"] = float(pt.mean())
    res["test_std"] = float(pt.std())

    np.save(os.path.join(PREDS_DIR, f"{tag}_oof.npy"), oof)
    np.save(os.path.join(PREDS_DIR, f"{tag}_test.npy"), pt)
    with open(os.path.join(PREDS_DIR, f"{tag}_metrics.json"), "w") as fh:
        json.dump(res, fh, indent=2)

    print(f"DONE {tag} in {time.time()-t0:.1f}s:\n" + json.dumps(res, indent=2), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb,xgb,cat,lgb_et,lgb_2stage")
    ap.add_argument("--label", default="minute", choices=vn.LABELS)
    a = ap.parse_args()
    for mt in a.models.split(","):
        train_family(mt.strip(), target_label=a.label)
