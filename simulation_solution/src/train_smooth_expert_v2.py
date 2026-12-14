"""Train a dedicated 5-fold Smooth-Passage Expert (LightGBM + XGBoost) on clean SA backgrounds + features_v2.

Evaluates on syn_v2_200k OOF (so it can participate cleanly in nested OOF stacking!)
AND on all 4 stress tests (RealSA, Dropout, Smooth, v9) + Test.csv.
"""
import json
import os
import pickle
import sys
import time
import numpy as np
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_v2
import features_v2

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("VESSEL_WORK", os.path.join(BASE, "work"))
CACHE = os.path.join(WORK, "cache")
MODELS_DIR = os.path.join(WORK, "models_v2")
PREDS_DIR = os.path.join(WORK, "preds_v2")
FOLD_OF = {1: 0, 5: 1, 9: 1, 10: 2, 13: 2, 2: 3, 6: 3, 3: 4, 4: 4, 7: 4}


def rmse(p, y, m=None):
    if m is not None:
        p, y = p[m], y[m]
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main():
    t0 = time.time()
    P = np.load(os.path.join(CACHE, "bg_pool_clean.npz"))
    PX, PS = P["X"], P["site"]
    with open(os.path.join(CACHE, "dicts_5fold.pkl"), "rb") as fh:
        dicts_list = pickle.load(fh)

    # Generate 100k clean smooth-passage dataset (45% zero, smooth whole-window CPA + 15% dropout injection)
    Xs, ys, sites, _, _, yalls, _ = sim_v2.generate_v2(
        PX, PS, 100000, np.random.default_rng(5555),
        p_zero=0.45, lo=-28.0, hi=10.0,
        p_bell_regime=0.0, p_stitch_regime=0.0, p_smooth_regime=1.0,
        p_bgchan=0.60, p_bg_dropout=0.15, label="minute", return_all=True,
    )
    Fb, _, cache_s = features_v2.extract_base_features(Xs)
    Fd = np.stack([features_v2.extract_dict_features(cache_s, dicts_list[k])[0] for k in range(5)], axis=0)
    fold_s = np.array([FOLD_OF[int(s)] for s in sites])
    print(f"Generated 100k smooth expert data in {time.time()-t0:.1f}s | mean y={ys.mean():.4f}", flush=True)

    # Load main syn_v2_200k + test + stress suites to get consistent OOF predictions
    D = np.load(os.path.join(CACHE, "syn_v2_200k.npz"))
    y_main = D["yall"][:, 1]
    fold_m = np.array([FOLD_OF[int(s)] for s in D["site"]])
    src_m = D["src"]
    F_base_m = D["F_base"]; F_dict_m = D["F_dict_folds"]

    T = np.load(os.path.join(CACHE, "test_features_v2.npz"))
    TF_base = T["F_base"]; TF_dict = T["F_dict_folds"]

    tag = "lgb_smooth_v2"
    oof_main = np.full(len(y_main), np.nan, dtype=np.float64)
    oof_own = np.full(len(ys), np.nan, dtype=np.float64)
    test_preds = []
    models = []

    for k in range(5):
        tr = fold_s != k
        va_s = fold_s == k
        Fk = np.hstack([Fb, Fd[k]])
        params = dict(
            objective="regression", metric="rmse", learning_rate=0.05,
            num_leaves=95, min_data_in_leaf=50, feature_fraction=0.55,
            bagging_fraction=0.80, bagging_freq=1, lambda_l2=2.0,
            max_bin=127, verbose=-1, num_threads=16, seed=700 + k,
        )
        dtr = lgb.Dataset(Fk[tr], ys[tr])
        dva = lgb.Dataset(Fk[va_s], ys[va_s], reference=dtr)
        m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        m.save_model(os.path.join(MODELS_DIR, f"{tag}_f{k}.txt"), num_iteration=m.best_iteration)
        models.append(m)

        oof_own[va_s] = np.clip(m.predict(Fk[va_s], num_iteration=m.best_iteration), 0.0, 1.0)
        # Predict strictly on held-out fold k of syn_v2_200k!
        ref_k = (src_m >= 0) & (src_m % 5 == k)
        va_m = (fold_m == k) & ((src_m < 0) | ref_k)
        Fm_k = np.hstack([F_base_m[va_m], F_dict_m[k, va_m]])
        oof_main[va_m] = np.clip(m.predict(Fm_k, num_iteration=m.best_iteration), 0.0, 1.0)
        FT_k = np.hstack([TF_base, TF_dict[k]])
        test_preds.append(np.clip(m.predict(FT_k, num_iteration=m.best_iteration), 0.0, 1.0))
        print(f"  fold {k} smooth_own_RMSE={rmse(oof_own[va_s], ys[va_s]):.5f} main_heldout_RMSE={rmse(oof_main[va_m], y_main[va_m]):.5f}", flush=True)

    # Stress evals
    sa = np.load(os.path.join(CACHE, "stress_real_sa.npz"))
    p_sa = np.zeros(len(sa["site"]))
    for k in range(5):
        mk = np.array([FOLD_OF[int(s)] == k for s in sa["site"]])
        Fk = np.hstack([sa["F_base"], sa["F_dict_folds"][k]])[mk]
        p_sa[mk] = np.clip(models[k].predict(Fk, num_iteration=models[k].best_iteration), 0.0, 1.0)

    ev = np.isfinite(oof_main)
    reg_id = D["reg_id"]
    res = {
        "tag": tag,
        "oof_rmse": rmse(oof_main, y_main, ev),
        "oof_score": 1.0 - rmse(oof_main, y_main, ev),
        "smooth_rmse": rmse(oof_main, y_main, ev & (reg_id == 2)),
        "own_smooth_rmse": rmse(oof_own, ys),
        "str_real_sa_rmse": rmse(p_sa, sa["y"]),
        "str_real_sa_gt02": float((p_sa > 0.2).mean()),
    }
    for st_tag, fname in [("dropout", "stress_dropout.npz"), ("smooth", "stress_smooth.npz"), ("v9", "stress_v9.npz")]:
        SD = np.load(os.path.join(CACHE, fname))
        y_st = SD["yall"][:, 1]
        fold_st = np.array([FOLD_OF[int(s)] for s in SD["site"]])
        src_st = SD["src"]
        ps = np.full(len(y_st), np.nan)
        for k in range(5):
            ref_k = (src_st >= 0) & (src_st % 5 == k)
            va = (fold_st == k) & ((src_st < 0) | ref_k)
            Fk = np.hstack([SD["F_base"], SD["F_dict_folds"][k]])[va]
            ps[va] = np.clip(models[k].predict(Fk, num_iteration=models[k].best_iteration), 0.0, 1.0)
        evs = np.isfinite(ps)
        res[f"str_{st_tag}_rmse"] = rmse(ps, y_st, evs)
        res[f"str_{st_tag}_score"] = 1.0 - res[f"str_{st_tag}_rmse"]

    pt = np.mean(test_preds, axis=0)
    res["test_mean"] = float(pt.mean())
    res["test_std"] = float(pt.std())
    np.save(os.path.join(PREDS_DIR, f"{tag}_oof.npy"), oof_main)
    np.save(os.path.join(PREDS_DIR, f"{tag}_test.npy"), pt)
    with open(os.path.join(PREDS_DIR, f"{tag}_metrics.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"DONE {tag} in {time.time()-t0:.1f}s:\n" + json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
