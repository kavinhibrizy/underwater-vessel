"""Out-of-fold propensity-balanced convex stacking, full stress-test audit, and submission generation."""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_v2

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("VESSEL_WORK", os.path.join(BASE, "work"))
DATA = os.environ.get("VESSEL_DATA", os.path.join(BASE, "data"))
CACHE = os.path.join(WORK, "cache")
MODELS_DIR = os.path.join(WORK, "models_v2")
PREDS_DIR = os.path.join(WORK, "preds_v2")
OUT_DIR = os.path.join(BASE, "simulation_solution", "out")
os.makedirs(OUT_DIR, exist_ok=True)
FOLD_OF = {1: 0, 5: 1, 9: 1, 10: 2, 13: 2, 2: 3, 6: 3, 3: 4, 4: 4, 7: 4}


def rmse(p, y, m=None, sw=None):
    if m is not None:
        p, y = p[m], y[m]
        if sw is not None:
            sw = sw[m]
    e2 = (p - y) ** 2
    if sw is not None:
        return float(np.sqrt(np.sum(sw * e2) / np.sum(sw)))
    return float(np.sqrt(np.mean(e2)))


def _project_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _solve_simplex_weighted(X, y, sw, steps=2500):
    sw_n = sw / np.sum(sw)
    G = (X.T * sw_n) @ X
    g = X.T @ (sw_n * y)
    L = max(float(np.linalg.norm(G, 2)), 1e-6)
    lr = 1.0 / L
    w = np.full(X.shape[1], 1.0 / X.shape[1])
    for _ in range(steps):
        w = _project_simplex(w - lr * (G @ w - g))
    return w


def _predict_saved_stress(tag, SD, is_real_sa=False):
    """Predict strictly on held-out folds for a saved v2 model on any stress suite."""
    site = SD["site"]
    fold = np.array([FOLD_OF[int(s)] for s in site])
    src = np.full(len(site), -1) if is_real_sa else SD["src"]
    p = np.full(len(site), np.nan, dtype=np.float64)

    is_online_seq = ("specresbigru" in tag) or ("acoustictransformer" in tag)
    is_tabnet = "tabresnet" in tag
    if is_online_seq:
        import torch
        torch.set_num_threads(8)
        X_img = nn_v2.prep_v2(SD["X"])
        X_phys = nn_v2.fast_skip_features(SD["X"])
        n_phys = X_phys.shape[1]
        for k in range(5):
            va = (fold == k) if is_real_sa else ((fold == k) & ((src < 0) | ((src >= 0) & (src % 5 == k))))
            ck = torch.load(os.path.join(MODELS_DIR, f"{tag}_f{k}.pt"), map_location="cpu", weights_only=False)
            m = nn_v2.SpecResBiGRU(n_phys=n_phys) if "specresbigru" in tag else nn_v2.AcousticTransformer(n_phys=n_phys)
            m.load_state_dict(ck["state"])
            Pk = np.clip((X_phys[va] - ck["mu"]) / ck["sd"], -10.0, 10.0).astype(np.float32)
            p[va] = np.clip(nn_v2.predict_seq_tta(m, X_img[va], Pk), 0.0, 1.0)
    elif is_tabnet:
        import torch
        for k in range(5):
            va = (fold == k) if is_real_sa else ((fold == k) & ((src < 0) | ((src >= 0) & (src % 5 == k))))
            ck = torch.load(os.path.join(MODELS_DIR, f"{tag}_f{k}.pt"), map_location="cpu", weights_only=False)
            Fk = np.hstack([SD["F_base"], SD["F_dict_folds"][k]])[va]
            m = nn_v2.TabResNet(Fk.shape[1], hid=256)
            m.load_state_dict(ck["state"])
            m.eval()
            Xk = torch.from_numpy(np.clip((Fk - ck["mu"]) / ck["sd"], -10.0, 10.0).astype(np.float32))
            with torch.no_grad():
                p[va] = np.clip(m(Xk).numpy(), 0.0, 1.0)
    elif tag.startswith("xgb"):
        import xgboost as xgb
        for k in range(5):
            va = (fold == k) if is_real_sa else ((fold == k) & ((src < 0) | ((src >= 0) & (src % 5 == k))))
            Fk = np.hstack([SD["F_base"], SD["F_dict_folds"][k]])[va]
            m = xgb.Booster()
            m.load_model(os.path.join(MODELS_DIR, f"{tag}_f{k}.json"))
            p[va] = np.clip(m.predict(xgb.DMatrix(Fk)), 0.0, 1.0)
    elif tag.startswith("cat"):
        from catboost import CatBoostRegressor
        for k in range(5):
            va = (fold == k) if is_real_sa else ((fold == k) & ((src < 0) | ((src >= 0) & (src % 5 == k))))
            Fk = np.hstack([SD["F_base"], SD["F_dict_folds"][k]])[va]
            m = CatBoostRegressor()
            m.load_model(os.path.join(MODELS_DIR, f"{tag}_f{k}.cbm"))
            p[va] = np.clip(m.predict(Fk), 0.0, 1.0)
    else:
        import lightgbm as lgb
        for k in range(5):
            va = (fold == k) if is_real_sa else ((fold == k) & ((src < 0) | ((src >= 0) & (src % 5 == k))))
            Fk = np.hstack([SD["F_base"], SD["F_dict_folds"][k]])[va]
            m = lgb.Booster(model_file=os.path.join(MODELS_DIR, f"{tag}_f{k}.txt"))
            p[va] = np.clip(m.predict(Fk), 0.0, 1.0)
    return p


def main():
    D = np.load(os.path.join(CACHE, "syn_v2_200k.npz"))
    y = D["yall"][:, 1]
    site = D["site"]
    src = D["src"]
    reg_id = D["reg_id"]
    fold = np.array([FOLD_OF[int(s)] for s in site])

    # Inverse-propensity weights on evaluated OOF rows: src>=0 clips were held out 1/5 per fold,
    # whereas src<0 (zero + smooth) were kept 5/5 per fold; weighting src>=0 by 5 restores exact sim_v2 balance!
    sw = np.where(src >= 0, 5.0, 1.0)

    tags = []
    for p in sorted(glob.glob(os.path.join(PREDS_DIR, "*_oof.npy"))):
        t = os.path.basename(p).replace("_oof.npy", "")
        if os.path.exists(os.path.join(PREDS_DIR, f"{t}_test.npy")):
            tags.append(t)

    print("Found trained v2 models:", tags)
    OOF = np.column_stack([np.load(os.path.join(PREDS_DIR, f"{t}_oof.npy")) for t in tags])
    TEST = np.column_stack([np.load(os.path.join(PREDS_DIR, f"{t}_test.npy")) for t in tags])
    ev = np.isfinite(OOF).all(1)
    y_bin = (y[ev] > 0).astype(int)

    print("\n=== INDIVIDUAL MODEL 5-FOLD HELD-OUT OOF RESULTS ===")
    for j, t in enumerate(tags):
        m_path = os.path.join(PREDS_DIR, f"{t}_metrics.json")
        meta = json.load(open(m_path)) if os.path.exists(m_path) else {}
        rm_raw = rmse(OOF[:, j], y, ev)
        rm_bal = rmse(OOF[:, j], y, ev, sw=sw)
        auc = roc_auc_score(y_bin, OOF[ev, j])
        print(
            f"  {t:28s}: rawRMSE={rm_raw:.5f} balScore={1-rm_bal:.5f} AUC={auc:.4f} | "
            f"zero={meta.get('zero_rmse',0):.4f} bell={meta.get('bell_rmse',0):.4f} "
            f"stitch={meta.get('stitch_rmse',0):.4f} smooth={meta.get('smooth_rmse',0):.4f} | "
            f"RealSA={meta.get('str_real_sa_rmse',0):.4f} Drop={meta.get('str_dropout_rmse',0):.4f} "
            f"SmoothStr={meta.get('str_smooth_rmse',0):.4f} v9Str={meta.get('str_v9_rmse',0):.4f}"
        )

    # Nested out-of-fold Convex Simplex Ensemble (propensity-balanced)
    nested_oof = np.zeros(len(y), dtype=np.float64)
    fold_weights = []
    for k in range(5):
        tr = ev & (fold != k)
        va = ev & (fold == k)
        w = _solve_simplex_weighted(OOF[tr], y[tr], sw[tr])
        fold_weights.append(w)
        nested_oof[va] = np.clip(OOF[va] @ w, 0.0, 1.0)

    w_mean = np.mean(fold_weights, axis=0)
    w_mean /= w_mean.sum()

    rm_raw_ens = rmse(nested_oof, y, ev)
    rm_bal_ens = rmse(nested_oof, y, ev, sw=sw)
    auc_ens = roc_auc_score(y_bin, nested_oof[ev])

    print("\n=== NESTED HELD-OUT OOF CONVEX ENSEMBLE ===")
    print(f"  Raw OOF RMSE          = {rm_raw_ens:.5f} (Score = {1.0 - rm_raw_ens:.5f})")
    print(f"  Balanced OOF RMSE     = {rm_bal_ens:.5f} (Score = {1.0 - rm_bal_ens:.5f})")
    print(f"  OOF Detection AUC     = {auc_ens:.4f}")
    print("  Final Convex Weights:")
    for t, wi in zip(tags, w_mean):
        print(f"    {t:28s}: {wi:.4f}")

    print("\n  Final Ensemble Per-Station & Per-Regime OOF RMSE:")
    for s in np.unique(site):
        rm_s = rmse(nested_oof, y, ev & (site == s), sw=sw)
        print(f"    station {int(s):2d}: balRMSE={rm_s:.5f} (Score={1-rm_s:.5f})")
    for rid, rnm in [(-1, "zero"), (0, "bell"), (1, "stitch"), (2, "smooth")]:
        rm_r = rmse(nested_oof, y, ev & (reg_id == rid), sw=sw)
        print(f"    regime {rnm:7s}: balRMSE={rm_r:.5f} (Score={1-rm_r:.5f})")

    # Evaluate final ensemble on all 4 stress-test suites!
    print("\n  Final Ensemble Stress-Test Audit (strictly held-out folds):")
    active = [(t, wi) for t, wi in zip(tags, w_mean) if wi > 0.005]
    w_act = np.array([wi for _, wi in active]); w_act /= w_act.sum()

    sa = np.load(os.path.join(CACHE, "stress_real_sa.npz"))
    p_sa = sum(wi * _predict_saved_stress(t, sa, is_real_sa=True) for (t, _), wi in zip(active, w_act))
    print(f"    Real SA Zeros (N={len(p_sa)}): RMSE={rmse(p_sa, sa['y']):.5f}, frac>0.2={(p_sa>0.2).mean():.4f}")

    for st_tag, fname in [("Dropout Stress", "stress_dropout.npz"), ("Smooth Stress", "stress_smooth.npz"), ("v9 Stress", "stress_v9.npz")]:
        SD = np.load(os.path.join(CACHE, fname))
        ys = SD["yall"][:, 1]
        ps = sum(wi * _predict_saved_stress(t, SD, is_real_sa=False) for (t, _), wi in zip(active, w_act))
        evs = np.isfinite(ps)
        rm_st = rmse(ps, ys, evs)
        print(f"    {st_tag:15s}        : RMSE={rm_st:.5f} (Score={1-rm_st:.5f})")

    p_v2 = np.clip(TEST @ w_mean, 0.0, 1.0)
    print(f"\n  v2 Ensemble Test stats: mean={p_v2.mean():.4f} std={p_v2.std():.4f} q={np.round(np.quantile(p_v2, [0,0.1,0.25,0.5,0.75,0.9,1.0]), 4).tolist()}")

    sub14_p = pd.read_csv(os.path.join(BASE, "submissions", "sub14_blend_sub11x0.6_sub12x0.4.csv"))["share_added_vessel"].to_numpy()
    sub12_p = pd.read_csv(os.path.join(BASE, "submissions", "sub12_blend_cnn_gbm_minute_v9.csv"))["share_added_vessel"].to_numpy()
    sub11_p = pd.read_csv(os.path.join(BASE, "submissions", "sub11_blend_sub02x0.75_sub07x0.25.csv"))["share_added_vessel"].to_numpy()
    sub02_p = pd.read_csv(os.path.join(BASE, "submissions", "sub02_gbm_parametric_lowprior.csv"))["share_added_vessel"].to_numpy()
    print(f"  Correlations: corr(sub14)={np.corrcoef(p_v2, sub14_p)[0,1]:.4f}, corr(sub12)={np.corrcoef(p_v2, sub12_p)[0,1]:.4f}, corr(sub11)={np.corrcoef(p_v2, sub11_p)[0,1]:.4f}, corr(sub02)={np.corrcoef(p_v2, sub02_p)[0,1]:.4f}")

    print("\n  Key Test rows (dropouts 110,171,388,1463 | bursts 29,5,1043 | smooth 1225):")
    for i in [110, 171, 388, 1463, 29, 5, 1043, 1225]:
        print(f"    row {i:4d}: v2_ens={p_v2[i]:.3f} | sub02={sub02_p[i]:.3f} sub12={sub12_p[i]:.3f} sub14={sub14_p[i]:.3f}")

    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"), dtype={"ID": str})
    T_df = pd.read_csv(os.path.join(DATA, "Test.csv"), dtype={"ID": str})

    def save_sub(path, p_arr):
        sub = pd.DataFrame({
            "ID": T_df["ID"],
            "share_added_vessel": np.round(np.clip(p_arr, 0.0, 1.0), 6),
            "score_added_vessel": np.round(np.clip(p_arr, 0.0, 1.0), 6),
        })
        sub = sample[["ID"]].merge(sub, on="ID", how="left")
        assert len(sub) == len(sample) and sub["ID"].is_unique and set(sub["ID"]) == set(sample["ID"])
        v = sub[["share_added_vessel", "score_added_vessel"]].to_numpy()
        assert np.isfinite(v).all() and ((v >= 0.0) & (v <= 1.0)).all()
        sub.to_csv(path, index=False)
        print(f"  Wrote {path} ({len(sub)} rows, mean={sub.share_added_vessel.mean():.4f})")

    save_sub(os.path.join(OUT_DIR, "sub_v2_ensemble.csv"), p_v2)
    save_sub(os.path.join(OUT_DIR, "sub_v2_hedge_sub14.csv"), 0.80 * p_v2 + 0.20 * sub14_p)


if __name__ == "__main__":
    main()
