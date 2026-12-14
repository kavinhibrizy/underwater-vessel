"""Train 5-fold deep models (TabResNet, SpecResBiGRU, AcousticTransformer) on held-out station+hull folds.

Strictly zero leakage:
  - StandardScaler for tabular/physics-skip features fit ONLY on fold k training split
  - Fold k NMF/VTUAD dictionary features used cleanly for fold k
  - Evaluates all 5 validation benchmarks + saves OOF and Test predictions.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
import nn_v2

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("VESSEL_WORK", os.path.join(BASE, "work"))
CACHE = os.path.join(WORK, "cache")
MODELS_DIR = os.path.join(WORK, "models_v2")
PREDS_DIR = os.path.join(WORK, "preds_v2")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PREDS_DIR, exist_ok=True)

FOLD_OF = {1: 0, 5: 1, 9: 1, 10: 2, 13: 2, 2: 3, 6: 3, 3: 4, 4: 4, 7: 4}

# Compact, high-signal physics/NMF/MCRA/SVD skip features for SpecResBiGRU & AcousticTransformer
SKIP_NAMES = [
    "phys_e_q15", "phys_e_q20", "phys_e_q25", "phys_e_q30", "phys_e_q40",
    "phys_m_q15", "phys_m_q20", "phys_m_q25", "phys_m_q30", "phys_m_q40", "phys_m_q50",
    "phys_c_q15", "phys_c_q25", "phys_c_q40", "phys_m_min2", "win_q50_minus_q25",
    "all_std", "all_iqr", "all_up_med", "all_dn_med", "all_up_minus_dn", "all_asym_ratio", "all_skew", "all_drop5_frac", "all_ac1", "all_up25_over_jump",
    "mid_std", "mid_up_med", "mid_dn_med", "mid_ac1",
    "hi_std", "hi_up_med", "hi_dn_med", "hi_ac1",
    "b20_std", "b20_up_med", "b20_dn_med", "b20_act_frac_6", "b20_n_runs_6", "b20_max_run_6", "b20_bell_runs_6",
    "corr_bb_mean", "corr_bb_nd_mean", "corr_bb_nd_mh_mean", "corr_bb_nd_hi_mean",
    "mcra_energy_share", "mcra_minute_share", "mcra_minute_max", "mcra_mh_minute_share", "mcra_active_3db", "mcra_active_6db", "mcra_snr_max",
    "svd_r1_ratio", "svd_r12_ratio", "svd_entropy", "svd_u1_pos_frac", "svd_u1_ac1", "svd_rank1_mean",
    "sep_r1_energy", "sep_r1_minute", "sep_r1_cell",
    "all_gini", "all_top3_eshare", "b20_gini", "exc_mid_lo_log", "exc_hi_lo_log", "n_minutes", "miss_m01", "miss_m15",
    "nmf_energy_share", "nmf_minute_share", "nmf_cell_share", "nmf_minute_max", "nmf_err_red",
    "vtuad_cos_max", "vtuad_cos_top3", "bg_cos_max", "vtuad_minus_bg_cos",
]


def rmse(p, y, mask=None):
    if mask is not None:
        p, y = p[mask], y[mask]
    return float(np.sqrt(np.mean((p - y) ** 2)))


def standardize_fit(X):
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-5)
    return mu, sd


def standardize_apply(X, mu, sd):
    return np.clip((X - mu) / sd, -10.0, 10.0).astype(np.float32)


def time_flip_batch(xb):
    """Exact time-flip for (B, 6, 15, 25) tensor preserving d1 channel sign/direction."""
    xf = torch.flip(xb, [2]).clone()
    c4 = xb[:, 4, :, :]
    c4_rev = torch.zeros_like(c4)
    c4_rev[:, 1:, :] = -torch.flip(c4[:, 1:, :], [1])
    xf[:, 4, :, :] = c4_rev
    return xf


def train_tabresnet(D, T, seed=42, epochs=18, bs=512, lr=2e-3):
    tag = "tabresnet_minute_v2"
    t0 = time.time()
    y = D["yall"][:, 1]
    site = D["site"]; src = D["src"]; reg_id = D["reg_id"]
    fold = np.array([FOLD_OF[int(s)] for s in site])
    F_base_all = D["F_base"]; F_dict_all = D["F_dict_folds"]
    TF_base = T["F_base"]; TF_dict = T["F_dict_folds"]
    in_dim = F_base_all.shape[1] + F_dict_all.shape[2]

    oof = np.full(len(y), np.nan, dtype=np.float64)
    test_preds = []
    models_meta = []

    print(f"\n=== Training {tag} (in_dim={in_dim}) ===", flush=True)
    for k in range(5):
        tf = time.time()
        torch.manual_seed(seed + k)
        ref_k = (src >= 0) & (src % 5 == k)
        tr = (fold != k) & (~ref_k)
        va = (fold == k) & ((src < 0) | ref_k)
        Fk = np.hstack([F_base_all, F_dict_all[k]])
        mu, sd = standardize_fit(Fk[tr])
        Xtr = torch.from_numpy(standardize_apply(Fk[tr], mu, sd))
        ytr = torch.from_numpy(y[tr].astype(np.float32))
        Xva = torch.from_numpy(standardize_apply(Fk[va], mu, sd))
        yva = y[va]

        m = nn_v2.TabResNet(in_dim, hid=256)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        spe = max(1, len(Xtr) // bs)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * spe, eta_min=1e-5)

        best_rmse = 9.9
        best_sd = None
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(len(Xtr))
            for i in range(spe):
                idx = perm[i * bs:(i + 1) * bs]
                pred = m(Xtr[idx])
                loss = F.mse_loss(pred, ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            m.eval()
            with torch.no_grad():
                pv = np.clip(m(Xva).numpy(), 0.0, 1.0)
            rm = rmse(pv, yva)
            if rm < best_rmse:
                best_rmse = rm
                best_sd = {kk: vv.cpu().clone() for kk, vv in m.state_dict().items()}
        m.load_state_dict(best_sd)
        m.eval()
        with torch.no_grad():
            oof[va] = np.clip(m(Xva).numpy(), 0.0, 1.0)
            FTk = standardize_apply(np.hstack([TF_base, TF_dict[k]]), mu, sd)
            test_preds.append(np.clip(m(torch.from_numpy(FTk)).numpy(), 0.0, 1.0))

        torch.save({"state": best_sd, "mu": mu, "sd": sd}, os.path.join(MODELS_DIR, f"{tag}_f{k}.pt"))
        models_meta.append((m, mu, sd))
        print(f"  fold {k} best_RMSE={best_rmse:.5f} ({time.time()-tf:.1f}s)", flush=True)

    return _finish_eval(tag, oof, test_preds, y, reg_id, models_meta, is_seq=False, skip_idx=None, t0=t0)


def train_seq_model(arch_name, D, T, seed=42, epochs=8, bs=768, lr=3.5e-3):
    tag = f"{arch_name.lower()}_minute_v2"
    t0 = time.time()
    X_raw = D["X"]
    y_min = D["yall"][:, 1]
    y_eng = D["yall"][:, 0]
    y_bin = (y_min > 0).astype(np.float32)
    site = D["site"]; src = D["src"]; reg_id = D["reg_id"]
    fold = np.array([FOLD_OF[int(s)] for s in site])

    all_names = list(D["names_base"]) + list(D["names_dict"])
    skip_idx = [all_names.index(nm) for nm in SKIP_NAMES]
    n_phys = len(skip_idx)
    n_base = D["F_base"].shape[1]
    base_skip_idx = [i for i in skip_idx if i < n_base]
    dict_skip_idx = [i - n_base for i in skip_idx if i >= n_base]
    assert skip_idx == base_skip_idx + [n_base + j for j in dict_skip_idx], "Order mismatch!"
    F_base_skip = D["F_base"][:, base_skip_idx]
    F_dict_skip = D["F_dict_folds"][:, :, dict_skip_idx]
    TF_base_skip = T["F_base"][:, base_skip_idx]
    TF_dict_skip = T["F_dict_folds"][:, :, dict_skip_idx]

    # Precompute 6-channel spectrogram inputs once (fits comfortably in 1.8 GB)
    tp = time.time()
    X_img_all = nn_v2.prep_v2(X_raw)
    XT_img = nn_v2.prep_v2(T["XT"])
    print(f"\n=== Training {tag} (img={X_img_all.shape}, n_phys={n_phys}) prep={time.time()-tp:.1f}s ===", flush=True)

    oof = np.full(len(y_min), np.nan, dtype=np.float64)
    test_preds = []
    models_meta = []

    for k in range(5):
        tf = time.time()
        torch.manual_seed(seed + k)
        ref_k = (src >= 0) & (src % 5 == k)
        tr = (fold != k) & (~ref_k)
        va = (fold == k) & ((src < 0) | ref_k)

        Fk_skip = np.hstack([F_base_skip, F_dict_skip[k]])
        mu, sd = standardize_fit(Fk_skip[tr])
        Ptr = torch.from_numpy(standardize_apply(Fk_skip[tr], mu, sd))
        Pva = standardize_apply(Fk_skip[va], mu, sd)

        Itr = torch.from_numpy(X_img_all[tr])
        Iva = X_img_all[va]
        ym_tr = torch.from_numpy(y_min[tr].astype(np.float32))
        ye_tr = torch.from_numpy(y_eng[tr].astype(np.float32))
        yb_tr = torch.from_numpy(y_bin[tr].astype(np.float32))
        ym_va = y_min[va]

        if arch_name == "SpecResBiGRU":
            m = nn_v2.SpecResBiGRU(n_phys=n_phys)
        else:
            m = nn_v2.AcousticTransformer(n_phys=n_phys)

        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1.5e-4)
        spe = max(1, len(Itr) // bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * spe, pct_start=0.2)

        best_rmse = 9.9
        best_sd = None
        for ep in range(epochs):
            te = time.time()
            m.train()
            perm = torch.randperm(len(Itr))
            tl = 0.0
            for i in range(spe):
                idx = perm[i * bs:(i + 1) * bs]
                xb = Itr[idx]
                if i % 2 == 1:
                    xb = time_flip_batch(xb)
                else:
                    xb = xb.clone()
                # Mild spectral jitter during training on observed cells (channels 0..3)
                noise = torch.randn_like(xb[:, :4]) * 0.025
                xb[:, :4] = xb[:, :4] + noise * xb[:, 5:6]
                pb = Ptr[idx]
                pm, pe, pc = m(xb, pb)
                loss = F.mse_loss(pm, ym_tr[idx]) + 0.20 * F.mse_loss(pe, ye_tr[idx]) + 0.04 * F.binary_cross_entropy_with_logits(pc, yb_tr[idx])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step(); sch.step()
                tl += float(loss.item())

            pv = np.clip(nn_v2.predict_seq_tta(m, Iva, Pva), 0.0, 1.0)
            rm = rmse(pv, ym_va)
            if rm < best_rmse:
                best_rmse = rm
                best_sd = {kk: vv.cpu().clone() for kk, vv in m.state_dict().items()}
            print(f"  f{k} ep{ep:02d} loss={tl/spe:.4f} val_RMSE={rm:.5f} ({time.time()-te:.1f}s)", flush=True)

        m.load_state_dict(best_sd)
        oof[va] = np.clip(nn_v2.predict_seq_tta(m, Iva, Pva), 0.0, 1.0)
        FTk_skip = standardize_apply(np.hstack([TF_base_skip, TF_dict_skip[k]]), mu, sd)
        test_preds.append(np.clip(nn_v2.predict_seq_tta(m, XT_img, FTk_skip), 0.0, 1.0))

        torch.save({"state": best_sd, "mu": mu, "sd": sd, "skip_idx": skip_idx}, os.path.join(MODELS_DIR, f"{tag}_f{k}.pt"))
        models_meta.append((m, mu, sd))
        print(f"  fold {k} DONE best_RMSE={best_rmse:.5f} ({time.time()-tf:.1f}s)", flush=True)

    return _finish_eval(tag, oof, test_preds, y_min, reg_id, models_meta, is_seq=True, skip_idx=skip_idx, t0=t0)


def _finish_eval(tag, oof, test_preds, y, reg_id, models_meta, is_seq, skip_idx, t0):
    ev = np.isfinite(oof)
    res = {
        "tag": tag,
        "oof_rmse": rmse(oof, y, ev),
        "oof_score": 1.0 - rmse(oof, y, ev),
        "zero_rmse": rmse(oof, y, ev & (reg_id == -1)),
        "bell_rmse": rmse(oof, y, ev & (reg_id == 0)),
        "stitch_rmse": rmse(oof, y, ev & (reg_id == 1)),
        "smooth_rmse": rmse(oof, y, ev & (reg_id == 2)),
    }

    # Stress evals
    sa = np.load(os.path.join(CACHE, "stress_real_sa.npz"))
    sa_site = sa["site"]
    p_sa = np.zeros(len(sa_site), dtype=np.float64)
    sa_img = nn_v2.prep_v2(sa["X"]) if is_seq else None
    for k in range(5):
        m_k = np.array([FOLD_OF[int(s)] == k for s in sa_site])
        m, mu, sd = models_meta[k]
        Fk = np.hstack([sa["F_base"], sa["F_dict_folds"][k]])[m_k]
        if is_seq:
            Pk = standardize_apply(Fk[:, skip_idx], mu, sd)
            p_sa[m_k] = np.clip(nn_v2.predict_seq_tta(m, sa_img[m_k], Pk), 0.0, 1.0)
        else:
            Xk = torch.from_numpy(standardize_apply(Fk, mu, sd))
            m.eval()
            with torch.no_grad():
                p_sa[m_k] = np.clip(m(Xk).numpy(), 0.0, 1.0)
    res["str_real_sa_rmse"] = rmse(p_sa, sa["y"])
    res["str_real_sa_gt02"] = float((p_sa > 0.2).mean())

    for st_tag, fname in [("dropout", "stress_dropout.npz"), ("smooth", "stress_smooth.npz"), ("v9", "stress_v9.npz")]:
        SD = np.load(os.path.join(CACHE, fname))
        ys = SD["yall"][:, 1]
        fold = np.array([FOLD_OF[int(s)] for s in SD["site"]])
        src = SD["src"]
        ps = np.full(len(ys), np.nan)
        sd_img = nn_v2.prep_v2(SD["X"]) if is_seq else None
        for k in range(5):
            ref_k = (src >= 0) & (src % 5 == k)
            va = (fold == k) & ((src < 0) | ref_k)
            m, mu, sd = models_meta[k]
            Fk = np.hstack([SD["F_base"], SD["F_dict_folds"][k]])[va]
            if is_seq:
                Pk = standardize_apply(Fk[:, skip_idx], mu, sd)
                ps[va] = np.clip(nn_v2.predict_seq_tta(m, sd_img[va], Pk), 0.0, 1.0)
            else:
                Xk = torch.from_numpy(standardize_apply(Fk, mu, sd))
                m.eval()
                with torch.no_grad():
                    ps[va] = np.clip(m(Xk).numpy(), 0.0, 1.0)
        evs = np.isfinite(ps)
        res[f"str_{st_tag}_rmse"] = rmse(ps, ys, evs)
        res[f"str_{st_tag}_score"] = 1.0 - res[f"str_{st_tag}_rmse"]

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
    ap.add_argument("--archs", default="TabResNet,SpecResBiGRU,AcousticTransformer")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(16)
    D = np.load(os.path.join(CACHE, "syn_v2_200k.npz"))
    T = np.load(os.path.join(CACHE, "test_features_v2.npz"))
    for arch in a.archs.split(","):
        arch = arch.strip()
        if arch == "TabResNet":
            train_tabresnet(D, T)
        else:
            train_seq_model(arch, D, T, epochs=a.epochs)
