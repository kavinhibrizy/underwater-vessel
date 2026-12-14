"""Online-trained 5-fold SpecResBiGRU & AcousticTransformer (zero background memorization!).

Generates fresh sim_v2 mixtures every epoch strictly from fold k training stations & hulls,
validates and saves OOF predictions on the exact syn_v2_200k.npz held-out fold k splits,
plus evaluates all 4 stress-test suites and Test.csv.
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
import sim_v2
import nn_v2

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("VESSEL_WORK", os.path.join(BASE, "work"))
DATA = os.environ.get("VESSEL_DATA", os.path.join(BASE, "data"))
CACHE = os.path.join(WORK, "cache")
MODELS_DIR = os.path.join(WORK, "models_v2")
PREDS_DIR = os.path.join(WORK, "preds_v2")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PREDS_DIR, exist_ok=True)
FOLD_OF = {1: 0, 5: 1, 9: 1, 10: 2, 13: 2, 2: 3, 6: 3, 3: 4, 4: 4, 7: 4}


def rmse(p, y, mask=None):
    if mask is not None:
        p, y = p[mask], y[mask]
    return float(np.sqrt(np.mean((p - y) ** 2)))


def time_flip_batch(xb):
    xf = torch.flip(xb, [2]).clone()
    c4 = xb[:, 4, :, :]
    c4_rev = torch.zeros_like(c4)
    c4_rev[:, 1:, :] = -torch.flip(c4[:, 1:, :], [1])
    xf[:, 4, :, :] = c4_rev
    return xf


def train_online_arch(arch_name, PX, PS, refs, ref_group, ref_clip, D, T, epochs=8, epoch_size=85000, bs=768, lr=3.0e-3, seed=42):
    tag = f"{arch_name.lower()}_online_v2"
    t0 = time.time()
    X_val_all = D["X"]
    y_min = D["yall"][:, 1]
    site = D["site"]; src = D["src"]; reg_id = D["reg_id"]
    fold = np.array([FOLD_OF[int(s)] for s in site])

    tp = time.time()
    I_val_all = nn_v2.prep_v2(X_val_all)
    P_val_all = nn_v2.fast_skip_features(X_val_all)
    IT = nn_v2.prep_v2(T["XT"])
    PT = nn_v2.fast_skip_features(T["XT"])
    n_phys = P_val_all.shape[1]
    print(f"\n=== Training {tag} (online epoch_size={epoch_size}, epochs={epochs}, n_phys={n_phys}) prep={time.time()-tp:.1f}s ===", flush=True)

    stations = np.unique(PS)
    oof = np.full(len(y_min), np.nan, dtype=np.float64)
    test_preds = []
    models_meta = []

    for k in range(5):
        tf = time.time()
        torch.manual_seed(seed + k)
        tr_st = np.array([s for s in stations if FOLD_OF[int(s)] != k])
        tr_refs = np.where(np.asarray(ref_group) % 5 != k)[0]

        ref_k = (src >= 0) & (src % 5 == k)
        va = (fold == k) & ((src < 0) | ref_k)
        Iva = I_val_all[va]
        Pva_raw = P_val_all[va]
        ym_va = y_min[va]

        # Fit StandardScaler for fast_skip_features on one training batch (no leakage!)
        rng_sc = np.random.default_rng(seed * 10 + k)
        X_sc, *_ = sim_v2.generate_v2(
            PX, PS, 15000, rng_sc, stations=tr_st, refs=refs, ref_group=ref_group,
            ref_idx=tr_refs, ref_clip=ref_clip, p_zero=0.18, lo=-20.0, hi=16.0,
            p_bell_regime=0.62, p_stitch_regime=0.16, p_smooth_regime=0.22,
            p_bgchan=0.60, p_bg_dropout=0.15, label="minute", return_all=True,
        )
        P_sc = nn_v2.fast_skip_features(X_sc)
        mu = P_sc.mean(axis=0, keepdims=True)
        sd = np.maximum(P_sc.std(axis=0, keepdims=True), 1e-5)
        Pva = np.clip((Pva_raw - mu) / sd, -10.0, 10.0).astype(np.float32)

        if arch_name == "SpecResBiGRU":
            m = nn_v2.SpecResBiGRU(n_phys=n_phys)
        else:
            m = nn_v2.AcousticTransformer(n_phys=n_phys)

        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=5e-4)
        spe = epoch_size // bs
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * spe, pct_start=0.2)

        best_rmse = 9.9
        best_sd = None
        for ep in range(epochs):
            te = time.time()
            rng_ep = np.random.default_rng(seed * 1000 + ep * 31 + k * 7)
            X_ep, _, _, _, _, yall_ep, _ = sim_v2.generate_v2(
                PX, PS, epoch_size, rng_ep, stations=tr_st, refs=refs, ref_group=ref_group,
                ref_idx=tr_refs, ref_clip=ref_clip, p_zero=0.18, lo=-20.0, hi=16.0,
                p_bell_regime=0.62, p_stitch_regime=0.16, p_smooth_regime=0.22,
                p_bgchan=0.60, p_bg_dropout=0.15, label="minute", return_all=True,
            )
            I_ep = torch.from_numpy(nn_v2.prep_v2(X_ep))
            P_ep = torch.from_numpy(np.clip((nn_v2.fast_skip_features(X_ep) - mu) / sd, -10.0, 10.0).astype(np.float32))
            ym_ep = torch.from_numpy(yall_ep[:, 1].astype(np.float32))
            ye_ep = torch.from_numpy(yall_ep[:, 0].astype(np.float32))
            yb_ep = torch.from_numpy((yall_ep[:, 1] > 0).astype(np.float32))
            tg = time.time() - te

            m.train()
            perm = torch.randperm(epoch_size)
            tl = 0.0
            for i in range(spe):
                idx = perm[i * bs:(i + 1) * bs]
                xb = I_ep[idx]
                if i % 2 == 1:
                    xb = time_flip_batch(xb)
                else:
                    xb = xb.clone()
                noise = torch.randn_like(xb[:, :4]) * 0.03
                xb[:, :4] = xb[:, :4] + noise * xb[:, 5:6]
                pb = P_ep[idx]
                pm, pe, pc = m(xb, pb)
                loss = F.mse_loss(pm, ym_ep[idx]) + 0.20 * F.mse_loss(pe, ye_ep[idx]) + 0.04 * F.binary_cross_entropy_with_logits(pc, yb_ep[idx])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step(); sch.step()
                tl += float(loss.item())

            pv = np.clip(nn_v2.predict_seq_tta(m, Iva, Pva), 0.0, 1.0)
            rm = rmse(pv, ym_va)
            if rm < best_rmse:
                best_rmse = rm
                best_sd = {kk: vv.cpu().clone() for kk, vv in m.state_dict().items()}
            print(f"  f{k} ep{ep:02d} gen={tg:.0f}s loss={tl/spe:.4f} val_RMSE={rm:.5f} ({time.time()-te:.0f}s)", flush=True)

        m.load_state_dict(best_sd)
        oof[va] = np.clip(nn_v2.predict_seq_tta(m, Iva, Pva), 0.0, 1.0)
        PT_k = np.clip((PT - mu) / sd, -10.0, 10.0).astype(np.float32)
        test_preds.append(np.clip(nn_v2.predict_seq_tta(m, IT, PT_k), 0.0, 1.0))
        torch.save({"state": best_sd, "mu": mu, "sd": sd}, os.path.join(MODELS_DIR, f"{tag}_f{k}.pt"))
        models_meta.append((m, mu, sd))
        print(f"  fold {k} DONE best_RMSE={best_rmse:.5f} ({time.time()-tf:.0f}s)", flush=True)

    # Full eval + 4 stress tests
    ev = np.isfinite(oof)
    res = {
        "tag": tag,
        "oof_rmse": rmse(oof, y_min, ev),
        "oof_score": 1.0 - rmse(oof, y_min, ev),
        "zero_rmse": rmse(oof, y_min, ev & (reg_id == -1)),
        "bell_rmse": rmse(oof, y_min, ev & (reg_id == 0)),
        "stitch_rmse": rmse(oof, y_min, ev & (reg_id == 1)),
        "smooth_rmse": rmse(oof, y_min, ev & (reg_id == 2)),
    }

    sa = np.load(os.path.join(CACHE, "stress_real_sa.npz"))
    sa_img = nn_v2.prep_v2(sa["X"])
    sa_phys = nn_v2.fast_skip_features(sa["X"])
    p_sa = np.zeros(len(sa["site"]))
    for k in range(5):
        mk = np.array([FOLD_OF[int(s)] == k for s in sa["site"]])
        m, mu, sd = models_meta[k]
        Pk = np.clip((sa_phys[mk] - mu) / sd, -10.0, 10.0).astype(np.float32)
        p_sa[mk] = np.clip(nn_v2.predict_seq_tta(m, sa_img[mk], Pk), 0.0, 1.0)
    res["str_real_sa_rmse"] = rmse(p_sa, sa["y"])
    res["str_real_sa_gt02"] = float((p_sa > 0.2).mean())

    for st_tag, fname in [("dropout", "stress_dropout.npz"), ("smooth", "stress_smooth.npz"), ("v9", "stress_v9.npz")]:
        SD = np.load(os.path.join(CACHE, fname))
        ys = SD["yall"][:, 1]
        fold_s = np.array([FOLD_OF[int(s)] for s in SD["site"]])
        src_s = SD["src"]
        sd_img = nn_v2.prep_v2(SD["X"])
        sd_phys = nn_v2.fast_skip_features(SD["X"])
        ps = np.full(len(ys), np.nan)
        for k in range(5):
            ref_k = (src_s >= 0) & (src_s % 5 == k)
            va = (fold_s == k) & ((src_s < 0) | ref_k)
            m, mu, sd = models_meta[k]
            Pk = np.clip((sd_phys[va] - mu) / sd, -10.0, 10.0).astype(np.float32)
            ps[va] = np.clip(nn_v2.predict_seq_tta(m, sd_img[va], Pk), 0.0, 1.0)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", default="SpecResBiGRU,AcousticTransformer")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--epoch_size", type=int, default=85000)
    a = ap.parse_args()
    torch.set_num_threads(16)

    P = np.load(os.path.join(CACHE, "bg_pool_clean.npz"))
    PX, PS = P["X"], P["site"]
    R = np.load(os.path.join(DATA, "vtuad", "vtuad_strict_vessel_refs.npz"), allow_pickle=True)
    refs, ref_group, ref_clip = list(R["refs"]), R["group"], R["clip"]
    D = np.load(os.path.join(CACHE, "syn_v2_200k.npz"))
    T = np.load(os.path.join(CACHE, "test_features_v2.npz"))

    for arch in a.archs.split(","):
        train_online_arch(arch.strip(), PX, PS, refs, ref_group, ref_clip, D, T, epochs=a.epochs, epoch_size=a.epoch_size)
