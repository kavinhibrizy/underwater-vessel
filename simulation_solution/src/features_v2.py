"""Advanced calibration-invariant, dropout-immune acoustic features (features_v2).

Exposes:
  - fit_dictionaries(pool_X, pool_site, refs, ref_group, hold_fold=None, ...)
  - extract_base_features(X) -> (F_base, names_base, cache)
  - extract_dict_features(cache, dicts) -> (F_dict, names_dict)
  - extract_features_v2(X, dicts=None) -> (F, names)
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn

W, B = vn.W, vn.B
FREQS = vn.FREQS
LOGF = vn.LOGF
FOLD_OF = {1: 0, 5: 1, 9: 1, 10: 2, 13: 2, 2: 3, 6: 3, 3: 4, 4: 4, 7: 4}


def _safe_nanq(x, q, axis=1):
    with np.errstate(invalid="ignore", divide="ignore"):
        return vn.nanq(x, q, axis=axis)


def _learn_nmf_basis(V, k=16, n_iter=30, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    N, _ = V.shape
    init_idx = rng.choice(N, k, replace=False)
    W_mat = np.maximum(V[init_idx].copy(), 1e-6)
    W_mat /= W_mat.sum(1, keepdims=True)
    H_mat = np.maximum(V @ W_mat.T, 1e-6)
    eps = 1e-12
    for _ in range(n_iter):
        num_h = V @ W_mat.T
        den_h = H_mat @ (W_mat @ W_mat.T) + eps
        H_mat *= num_h / den_h
        num_w = H_mat.T @ V
        den_w = (H_mat.T @ H_mat) @ W_mat + eps
        W_mat *= num_w / den_w
        W_mat = np.maximum(W_mat, 1e-7)
        W_mat /= W_mat.sum(1, keepdims=True)
    return W_mat


def fit_dictionaries(pool_X, pool_site, refs, ref_group, hold_fold=None, n_bg=16, n_ves=16, seed=0):
    """Fit calibration-invariant unit-L1/L2 spectral dictionaries strictly on train stations & hulls."""
    rng = np.random.default_rng(seed)
    if hold_fold is None:
        st_mask = np.ones(len(pool_site), dtype=bool)
    else:
        st_mask = np.array([FOLD_OF[int(s)] != hold_fold for s in pool_site])
    idx_bg = np.where(st_mask)[0]
    pick = rng.choice(idx_bg, min(12000, len(idx_bg)), replace=False)
    Xb = pool_X[pick].astype(np.float64)
    med_b = np.nanmedian(Xb, axis=1)
    ok_b = np.isfinite(med_b).all(1)
    lin_b = vn.db2lin(med_b[ok_b])
    lin_b = lin_b / np.maximum(lin_b.sum(1, keepdims=True), 1e-30)
    W_bg = _learn_nmf_basis(lin_b, k=n_bg, n_iter=30, rng=rng)

    ves_rows = []
    for r, g in zip(refs, ref_group):
        if hold_fold is not None and (int(g) % 5 == hold_fold):
            continue
        r_lin = np.asarray(r, dtype=np.float64)
        ok_r = np.isfinite(r_lin).all(1) & (r_lin.sum(1) > 0)
        if ok_r.any():
            rn = r_lin[ok_r] / np.maximum(r_lin[ok_r].sum(1, keepdims=True), 1e-30)
            ves_rows.append(rn)
    V_ves = np.concatenate(ves_rows, axis=0)
    W_ves = _learn_nmf_basis(V_ves, k=n_ves, n_iter=35, rng=rng)

    v_log = np.log10(np.maximum(W_ves, 1e-12))
    v_log -= v_log.mean(1, keepdims=True)
    v_log /= np.maximum(np.linalg.norm(v_log, axis=1, keepdims=True), 1e-9)

    b_log = np.log10(np.maximum(W_bg, 1e-12))
    b_log -= b_log.mean(1, keepdims=True)
    b_log /= np.maximum(np.linalg.norm(b_log, axis=1, keepdims=True), 1e-9)

    return {
        "W_bg": W_bg.astype(np.float64),
        "W_ves": W_ves.astype(np.float64),
        "V_log": v_log.astype(np.float64),
        "B_log": b_log.astype(np.float64),
    }


def _batched_guided_nmf(lin, mok, dicts, batch_size=2048, n_iter=18):
    N = len(lin)
    W_bg, W_ves = dicts["W_bg"], dicts["W_ves"]
    Kb, Kv = len(W_bg), len(W_ves)

    out_e = np.zeros(N, np.float32)
    out_m = np.zeros(N, np.float32)
    out_c = np.zeros(N, np.float32)
    out_m_max = np.zeros(N, np.float32)
    out_m_std = np.zeros(N, np.float32)
    out_err_bg = np.zeros(N, np.float32)
    out_err_full = np.zeros(N, np.float32)
    out_err_red = np.zeros(N, np.float32)
    out_bg_ratio = np.zeros(N, np.float32)

    W_static = np.vstack([W_bg, W_ves])
    eps = 1e-12

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        M = e - s
        Vb = np.where(mok[s:e, :, None], np.nan_to_num(lin[s:e]), 0.0)
        nmin = np.maximum(mok[s:e].sum(1), 1)
        scale = np.maximum(Vb.sum((1, 2)) / nmin, 1e-30)[:, None, None]
        V = Vb / scale

        fl_q20 = _safe_nanq(np.where(mok[s:e, :, None], lin[s:e], np.nan), 20, axis=1)
        fl_q20 = np.nan_to_num(fl_q20)
        w_self = fl_q20 / np.maximum(fl_q20.sum(1, keepdims=True), 1e-30)

        W_all = np.empty((M, 1 + Kb + Kv, B), dtype=np.float64)
        W_all[:, 0, :] = np.maximum(w_self, 1e-7)
        W_all[:, 1:, :] = W_static[None, :, :]
        W_all /= np.maximum(W_all.sum(2, keepdims=True), 1e-30)

        W_b = W_all[:, :1 + Kb, :]
        Hb = np.full((M, W, 1 + Kb), 1.0 / (1 + Kb), dtype=np.float64) * mok[s:e, :, None]
        WT_b = np.einsum("mkf,mjf->mkj", W_b, W_b)
        VWT_b = np.einsum("mtf,mkf->mtk", V, W_b)
        for _ in range(12):
            Hb *= VWT_b / (np.einsum("mtk,mkj->mtj", Hb, WT_b) + eps)
        recon_b = np.einsum("mtk,mkf->mtf", Hb, W_b)
        v_norm = np.maximum(np.sqrt((V ** 2).sum((1, 2))), eps)
        err_bg = np.sqrt(((V - recon_b) ** 2 * mok[s:e, :, None]).sum((1, 2))) / v_norm

        H = np.empty((M, W, 1 + Kb + Kv), dtype=np.float64)
        H[:, :, :1 + Kb] = Hb
        H[:, :, 1 + Kb:] = 0.08
        H *= mok[s:e, :, None]
        WT = np.einsum("mkf,mjf->mkj", W_all, W_all)
        VWT = np.einsum("mtf,mkf->mtk", V, W_all)
        l1_ves = np.zeros(1 + Kb + Kv, dtype=np.float64)
        l1_ves[1 + Kb:] = 0.004
        for _ in range(n_iter):
            H *= VWT / (np.einsum("mtk,mkj->mtj", H, WT) + l1_ves[None, None, :] + eps)

        recon_full = np.einsum("mtk,mkf->mtf", H, W_all)
        err_full = np.sqrt(((V - recon_full) ** 2 * mok[s:e, :, None]).sum((1, 2))) / v_norm

        A_ves = np.where(mok[s:e, :, None], np.einsum("mtk,mkf->mtf", H[:, :, 1 + Kb:], W_all[:, 1 + Kb:, :]), 0.0)
        B_est = np.where(mok[s:e, :, None], np.einsum("mtk,mkf->mtf", H[:, :, :1 + Kb], W_all[:, :1 + Kb, :]), 0.0)
        tot = np.maximum(A_ves + B_est, eps)

        out_e[s:e] = np.clip(A_ves.sum((1, 2)) / np.maximum(tot.sum((1, 2)), eps), 0.0, 1.0)
        m_sh = np.where(mok[s:e], A_ves.sum(2) / np.maximum(tot.sum(2), eps), np.nan)
        out_m[s:e] = np.clip(np.nanmean(m_sh, 1), 0.0, 1.0)
        out_m_max[s:e] = np.clip(np.nanmax(m_sh, 1), 0.0, 1.0)
        out_m_std[s:e] = np.nanstd(m_sh, 1)
        out_c[s:e] = np.nanmean(np.where(mok[s:e, :, None], np.clip(A_ves / tot, 0.0, 1.0), np.nan), axis=(1, 2))
        out_err_bg[s:e] = err_bg
        out_err_full[s:e] = err_full
        out_err_red[s:e] = (err_bg - err_full) / (err_bg + 1e-6)
        out_bg_ratio[s:e] = H[:, :, 0].sum(1) / np.maximum(H[:, :, :1 + Kb].sum((1, 2)), eps)

    return np.column_stack([
        out_e, out_m, out_c, out_m_max, out_m_std, out_err_bg, out_err_full, out_err_red, out_bg_ratio
    ]).astype(np.float32), [
        "nmf_energy_share", "nmf_minute_share", "nmf_cell_share", "nmf_minute_max", "nmf_minute_std",
        "nmf_err_bg", "nmf_err_full", "nmf_err_red", "nmf_self_bg_ratio"
    ]


def _mcra_features(X, lin, mok):
    Xf = X.copy()
    for t in range(1, W):
        miss = ~mok[:, t]
        Xf[miss, t] = Xf[miss, t - 1]
    for t in range(W - 2, -1, -1):
        miss = ~np.isfinite(Xf[:, t, 0])
        Xf[miss, t] = Xf[miss, t + 1]

    pad = np.pad(Xf, ((0, 0), (1, 1), (0, 0)), mode="edge")
    win3 = np.stack([pad[:, :-2, :], pad[:, 1:-1, :], pad[:, 2:, :]], axis=2)
    med3 = np.median(win3, axis=2)
    X_clean = np.maximum(Xf, med3 - 1.0)
    lin_clean = vn.db2lin(X_clean)

    S_fwd = np.empty_like(lin_clean)
    S_bwd = np.empty_like(lin_clean)
    S_fwd[:, 0] = lin_clean[:, 0]
    S_bwd[:, -1] = lin_clean[:, -1]
    a = 0.65
    for t in range(1, W):
        S_fwd[:, t] = a * S_fwd[:, t - 1] + (1.0 - a) * lin_clean[:, t]
    for t in range(W - 2, -1, -1):
        S_bwd[:, t] = a * S_bwd[:, t + 1] + (1.0 - a) * lin_clean[:, t]
    S_sm = 0.5 * (S_fwd + S_bwd)

    pad_s = np.pad(S_sm, ((0, 0), (3, 3), (0, 0)), mode="edge")
    N_mcra = np.min(np.stack([pad_s[:, k:k + W, :] for k in range(7)], axis=2), axis=2) * 1.10
    for _ in range(2):
        ratio = lin_clean / np.maximum(N_mcra, 1e-30)
        bg_prob = np.clip(1.0 - (ratio - 1.2) / 3.0, 0.05, 0.95)
        alpha_d = 0.85 + 0.14 * (1.0 - bg_prob)
        N_cur = np.mean(N_mcra, axis=1, keepdims=True)
        for t in range(W):
            N_mcra[:, t] = alpha_d[:, t] * N_mcra[:, t] + (1.0 - alpha_d[:, t]) * np.minimum(lin_clean[:, t], 2.5 * N_cur[:, 0])

    lin_obs = np.where(mok[:, :, None], np.nan_to_num(lin), 0.0)
    excess = np.maximum(lin_obs - N_mcra, 0.0) * mok[:, :, None]
    tot_obs = np.maximum(lin_obs, 1e-30)

    e_sh = excess.sum((1, 2)) / np.maximum(lin_obs.sum((1, 2)), 1e-30)
    m_sh = np.where(mok, excess.sum(2) / np.maximum(lin_obs.sum(2), 1e-30), np.nan)
    c_sh = np.where(mok[:, :, None], excess / tot_obs, np.nan)
    m_mh = np.where(mok, excess[:, :, 9:].sum(2) / np.maximum(lin_obs[:, :, 9:].sum(2), 1e-30), np.nan)
    snr_db = np.where(mok, vn.lin2db(np.maximum(lin_obs.sum(2), 1e-30) / np.maximum((N_mcra * mok[:, :, None]).sum(2), 1e-30)), np.nan)

    return {
        "mcra_energy_share": e_sh.astype(np.float32),
        "mcra_minute_share": np.nanmean(m_sh, 1).astype(np.float32),
        "mcra_minute_max": np.nanmax(m_sh, 1).astype(np.float32),
        "mcra_cell_share": np.nanmean(c_sh, axis=(1, 2)).astype(np.float32),
        "mcra_mh_minute_share": np.nanmean(m_mh, 1).astype(np.float32),
        "mcra_active_3db": np.nanmean(snr_db >= 2.9999, 1).astype(np.float32),
        "mcra_active_6db": np.nanmean(snr_db >= 5.9999, 1).astype(np.float32),
        "mcra_snr_max": np.nanmax(snr_db, 1).astype(np.float32),
        "mcra_snr_mean": np.nanmean(snr_db, 1).astype(np.float32),
    }


def _svd_rpca_features(X, lin, mok):
    N = len(X)
    q25_b = _safe_nanq(X, 25, axis=1)
    X_ex = np.where(mok[:, :, None], np.maximum(X - q25_b[:, None, :], -3.0), 0.0)
    U, S, Vt = np.linalg.svd(X_ex, full_matrices=False)
    s2 = S ** 2
    s2_sum = np.maximum(s2.sum(1), 1e-9)
    r1_ratio = s2[:, 0] / s2_sum
    r12_ratio = (s2[:, 0] + s2[:, 1]) / s2_sum
    p_s = s2 / s2_sum[:, None]
    sv_entropy = -np.sum(np.where(p_s > 1e-12, p_s * np.log(p_s + 1e-12), 0.0), axis=1)

    u1 = U[:, :, 0]
    v1 = Vt[:, 0, :]
    sign = np.where(np.abs(u1.max(1)) >= np.abs(u1.min(1)), 1.0, -1.0)
    u1 = u1 * sign[:, None]
    v1 = v1 * sign[:, None]
    u1_masked = np.where(mok, u1, np.nan)
    u1_max = np.nanmax(u1_masked, 1)
    u1_med = _safe_nanq(u1_masked, 50, 1)
    u1_min = np.nanmin(u1_masked, 1)
    u1_pos_frac = np.nanmean(u1_masked > 0.15, 1)
    u1_d1 = np.nanmean(np.abs(np.diff(u1_masked, axis=1)), 1)
    u1_ac1 = np.nansum((u1_masked[:, 1:] - u1_med[:, None]) * (u1_masked[:, :-1] - u1_med[:, None]), 1) / (
        np.nansum((u1_masked - u1_med[:, None]) ** 2, 1) + 1e-9
    )

    rank1_db = np.maximum(S[:, 0:1, None] * u1[:, :, None] * v1[:, None, :], 0.0)
    rank1_mean = np.nanmean(np.where(mok[:, :, None], rank1_db, np.nan), axis=(1, 2))
    v1_lo = v1[:, :9].mean(1)
    v1_mid = v1[:, 9:17].mean(1)
    v1_hi = v1[:, 17:].mean(1)

    nmin = np.maximum(mok.sum(1), 1)
    Vb = np.where(mok[:, :, None], np.nan_to_num(lin), 0.0)
    scale = np.maximum(Vb.sum((1, 2)) / nmin, 1e-30)[:, None, None]
    V = Vb / scale
    bf = _safe_nanq(np.where(mok[:, :, None], lin, np.nan), 25, 1) / scale[:, 0, :]
    bf = np.maximum(np.nan_to_num(bf), 1e-8)
    bt = np.ones((N, W), dtype=np.float64) * mok
    for _ in range(5):
        ratio_tb = np.where(mok[:, :, None], V / np.maximum(bf[:, None, :], 1e-8), np.nan)
        bt = np.nan_to_num(_safe_nanq(ratio_tb, 25, axis=2)) * mok
        ratio_fb = np.where(mok[:, :, None], V / np.maximum(bt[:, :, None], 1e-8), np.nan)
        bf = np.maximum(np.nan_to_num(_safe_nanq(ratio_fb, 25, axis=1)), 1e-8)
    L_bg = bt[:, :, None] * bf[:, None, :]
    S_ves = np.maximum(V - L_bg, 0.0) * mok[:, :, None]
    sep_e = S_ves.sum((1, 2)) / np.maximum(V.sum((1, 2)), 1e-9)
    sep_m = np.nanmean(np.where(mok, S_ves.sum(2) / np.maximum(V.sum(2), 1e-9), np.nan), 1)
    sep_c = np.nanmean(np.where(mok[:, :, None], S_ves / np.maximum(V, 1e-9), np.nan), axis=(1, 2))

    return {
        "svd_r1_ratio": r1_ratio,
        "svd_r12_ratio": r12_ratio,
        "svd_entropy": sv_entropy,
        "svd_s1": S[:, 0],
        "svd_s2": S[:, 1],
        "svd_u1_max_med": u1_max - u1_med,
        "svd_u1_med_min": u1_med - u1_min,
        "svd_u1_pos_frac": u1_pos_frac,
        "svd_u1_d1": u1_d1,
        "svd_u1_ac1": u1_ac1,
        "svd_rank1_mean": rank1_mean,
        "svd_v1_lo": v1_lo,
        "svd_v1_mid": v1_mid,
        "svd_v1_hi": v1_hi,
        "sep_r1_energy": sep_e,
        "sep_r1_minute": sep_m,
        "sep_r1_cell": sep_c,
    }


def extract_base_features(X):
    """Extract all 524 dictionary-free features + light cache for fast per-fold dictionary matching."""
    X = np.asarray(X, dtype=np.float64)
    N = len(X)
    obs = np.isfinite(X)
    mok = obs.all(2)
    nmin = np.maximum(mok.sum(1), 1)
    lin = np.where(obs, vn.db2lin(np.nan_to_num(X)), np.nan)

    feats, names = [], []

    def add(v, n):
        feats.append(np.asarray(v, np.float64).reshape(N, -1))
        names.extend(n if isinstance(n, list) else [n])

    tot_band = np.nansum(lin, 1)
    E = np.maximum(tot_band.sum(1), 1e-30)
    m_lin = np.nansum(lin, 2)

    for q in [10, 15, 20, 25, 30, 40, 50]:
        fl = _safe_nanq(lin, q, 1)
        fl_sum = fl.sum(1)
        add(np.clip(1.0 - (fl_sum * nmin) / E, 0.0, 1.0), f"phys_e_q{q}")
        add(np.nanmean(np.where(mok, np.clip(1.0 - fl_sum[:, None] / np.maximum(m_lin, 1e-30), 0.0, 1.0), np.nan), 1), f"phys_m_q{q}")
        add(np.nanmean(np.where(mok[:, :, None], np.clip(1.0 - fl[:, None, :] / np.maximum(lin, 1e-30), 0.0, 1.0), np.nan), axis=(1, 2)), f"phys_c_q{q}")
        if q in (15, 25, 40):
            add(np.clip(1.0 - (fl * nmin[:, None]) / np.maximum(tot_band, 1e-30), 0.0, 1.0),
                [f"phys_band_q{q}_{b}" for b in range(B)])

    lin_srt = np.sort(np.where(np.isfinite(lin), lin, np.inf), 1)
    fl_min2 = np.where(np.isfinite(lin_srt[:, 1, :]), lin_srt[:, 1, :], lin_srt[:, 0, :])
    add(np.clip(1.0 - (fl_min2.sum(1) * nmin) / E, 0.0, 1.0), "phys_e_min2")
    add(np.nanmean(np.where(mok, np.clip(1.0 - fl_min2.sum(1)[:, None] / np.maximum(m_lin, 1e-30), 0.0, 1.0), np.nan), 1), "phys_m_min2")

    q25_level = _safe_nanq(X.reshape(N, -1), 25, 1)[:, None]
    q50_level = _safe_nanq(X.reshape(N, -1), 50, 1)[:, None]
    add(q50_level - q25_level, "win_q50_minus_q25")
    for q in [15, 25, 50, 75, 90, 100]:
        add(_safe_nanq(X, q, 1) - q25_level, [f"bq{q}_rel25_{b}" for b in range(B)])

    groups = {"all": slice(0, 25), "lo": slice(0, 9), "mid": slice(9, 17), "hi": slice(17, 25), "b20": slice(20, 21)}
    for g, sl in groups.items():
        m = np.where(mok, vn.lin2db(np.maximum(np.nansum(lin[:, :, sl], 2), 1e-30)), np.nan)
        m_min = np.nanmin(m, 1)
        m_max = np.nanmax(m, 1)
        m_q25 = _safe_nanq(m, 25, 1)
        m_med = _safe_nanq(m, 50, 1)
        m_q75 = _safe_nanq(m, 75, 1)
        up_med = m_max - m_med
        up_q25 = m_max - m_q25
        dn_med = m_med - m_min
        dn_q25 = m_q25 - m_min
        add(m_max - m_min, f"{g}_range")
        add(np.nanstd(m, 1), f"{g}_std")
        add(m_q75 - m_q25, f"{g}_iqr")
        add(up_med, f"{g}_up_med")
        add(up_q25, f"{g}_up_q25")
        add(dn_med, f"{g}_dn_med")
        add(dn_q25, f"{g}_dn_q25")
        add(up_med / (dn_med + 0.5), f"{g}_asym_ratio")
        add(up_med - dn_med, f"{g}_up_minus_dn")
        mc = m - np.nanmean(m, 1, keepdims=True)
        m_sd = np.nanstd(m, 1) + 1e-6
        add(np.nanmean((mc / m_sd[:, None]) ** 3, 1), f"{g}_skew")
        add(np.nanmean(m < (m_med[:, None] - 5.0001), 1), f"{g}_drop5_frac")
        for qp in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
            add(_safe_nanq(m, qp, 1) - m_q25, f"{g}_qp{qp}_rel25")
        d1 = np.diff(m, axis=1)
        add(np.nanmean(np.abs(d1), 1), f"{g}_mean_abs_diff")
        add(up_q25 / (np.nanmean(np.abs(d1), 1) + 0.1), f"{g}_up25_over_jump")
        add(np.nanmax(np.abs(d1), 1), f"{g}_max_abs_diff")
        am = np.nanargmax(np.where(np.isnan(m), -np.inf, m), 1)
        add(np.minimum(am, W - 1 - am), f"{g}_argmax_edge_dist")
        num = np.nansum(mc[:, 1:] * mc[:, :-1], 1)
        den = np.nansum(mc ** 2, 1) + 1e-9
        add(num / den, f"{g}_ac1")

    bb_db = np.where(mok, vn.lin2db(np.maximum(m_lin, 1e-30)), np.nan)
    Xc = X - np.nanmean(X, 1, keepdims=True)
    bc = np.where(mok[:, :, None], (bb_db - np.nanmean(bb_db, 1, keepdims=True))[:, :, None], np.nan)
    cor = np.nansum(Xc * bc, 1) / np.sqrt(np.nansum(Xc ** 2, 1) * np.nansum(bc ** 2, 1) + 1e-9)
    add(np.nan_to_num(cor), [f"corr_bb_{b}" for b in range(B)])
    add(np.nan_to_num(np.nanmean(cor, 1)), "corr_bb_mean")
    exc_q25 = np.nanmax(X, 1) - _safe_nanq(X, 25, 1)
    add(np.nanmean(exc_q25, 1), "excess_q25_mean")
    add(np.polyfit(LOGF, np.nan_to_num(exc_q25).T, 1)[0], "excess_q25_slope")
    spec50 = _safe_nanq(X, 50, 1)
    add(np.polyfit(LOGF, np.nan_to_num(spec50).T, 1)[0], "spec50_slope")
    add(nmin, "n_minutes")
    add((~mok[:, 0]).astype(np.float64), "miss_m01")
    add((~mok[:, 14]).astype(np.float64), "miss_m15")

    mcra_d = _mcra_features(X, lin, mok)
    for k, v in mcra_d.items():
        add(v, k)

    svd_d = _svd_rpca_features(X, lin, mok)
    for k, v in svd_d.items():
        add(v, k)

    # Burst runs, Lorenz/Gini, dropout-masked coherence, calibration-invariant excess spectrum
    mid_lin = np.nansum(lin[:, :, 9:17], axis=2)
    mid_db = np.where(mok, vn.lin2db(np.maximum(mid_lin, 1e-30)), np.nan)
    b20_db = np.where(mok, X[:, :, 20], np.nan)

    for tag, arr in [("bb", bb_db), ("mid", mid_db), ("b20", b20_db)]:
        q25 = _safe_nanq(arr, 25, axis=1)[:, None]
        ex = arr - q25
        for thr in (3.0, 6.0, 10.0):
            active = np.isfinite(ex) & (ex >= thr - 1e-4)
            n_runs = np.zeros(N)
            max_run = np.zeros(N)
            bell_cnt = np.zeros(N)
            for i in range(N):
                cur = mr = nr = bc_i = 0
                st = -1
                row = active[i]
                for m in range(W):
                    if row[m]:
                        if cur == 0:
                            st = m
                        cur += 1
                        mr = max(mr, cur)
                    else:
                        if cur > 0:
                            nr += 1
                            if cur >= 3:
                                seg = arr[i, st:st + cur]
                                if seg[cur // 2] >= seg[0] and seg[cur // 2] >= seg[-1]:
                                    bc_i += 1
                        cur = 0
                if cur > 0:
                    nr += 1
                    if cur >= 3:
                        seg = arr[i, st:st + cur]
                        if seg[cur // 2] >= seg[0] and seg[cur // 2] >= seg[-1]:
                            bc_i += 1
                n_runs[i] = nr
                max_run[i] = mr
                bell_cnt[i] = bc_i
            add(active.mean(1), f"{tag}_act_frac_{int(thr)}")
            add(n_runs, f"{tag}_n_runs_{int(thr)}")
            add(max_run, f"{tag}_max_run_{int(thr)}")
            add(bell_cnt, f"{tag}_bell_runs_{int(thr)}")

    for tag, elin in [("all", m_lin), ("lo", np.nansum(lin[:, :, :9], 2)),
                      ("mid", mid_lin), ("hi", np.nansum(lin[:, :, 17:], 2)),
                      ("b20", lin[:, :, 20])]:
        e_ok = np.where(mok, elin, np.nan)
        es = np.sort(np.where(np.isfinite(e_ok), e_ok, np.inf), 1)
        gini = np.zeros(N)
        top1_sh = np.zeros(N)
        top3_sh = np.zeros(N)
        for i in range(N):
            k = int(nmin[i])
            v = es[i, :k]
            s = v.sum() + 1e-30
            top1_sh[i] = v[-1] / s
            top3_sh[i] = v[-min(3, k):].sum() / s
            idx = np.arange(1, k + 1)
            gini[i] = (2.0 * np.sum(idx * v) / (k * s)) - (k + 1.0) / k
        add(gini, f"{tag}_gini")
        add(top1_sh, f"{tag}_top1_eshare")
        add(top3_sh, f"{tag}_top3_eshare")

    bb_med = _safe_nanq(bb_db, 50, 1)[:, None]
    mok_nodrop = mok & np.isfinite(bb_db) & (bb_db >= bb_med - 5.0)
    use_m = np.where(mok_nodrop.sum(1, keepdims=True) >= 5, mok_nodrop, mok)
    Xc_nd = np.where(use_m[:, :, None], X, np.nan)
    Xd = Xc_nd - np.nanmean(Xc_nd, 1, keepdims=True)
    bc_nd = np.where(use_m, bb_db, np.nan)
    bd = (bc_nd - np.nanmean(bc_nd, 1, keepdims=True))[:, :, None]
    cor_nd = np.nansum(Xd * bd, 1) / np.sqrt(np.nansum(Xd ** 2, 1) * np.nansum(bd ** 2, 1) + 1e-9)
    add(np.nan_to_num(cor_nd), [f"corr_bb_nd_{b}" for b in range(B)])
    add(np.nan_to_num(np.nanmean(cor_nd, 1)), "corr_bb_nd_mean")
    add(np.nan_to_num(np.nanmean(cor_nd[:, 9:], 1)), "corr_bb_nd_mh_mean")
    add(np.nan_to_num(np.nanmean(cor_nd[:, 17:], 1)), "corr_bb_nd_hi_mean")

    # Calibration-invariant normalized linear tensor & excess unit spectrum
    lin_norm = np.where(mok[:, :, None], np.nan_to_num(lin), np.nan)
    win_scale = np.maximum(np.nansum(lin_norm, axis=(1, 2)) / nmin, 1e-30)[:, None, None]
    lin_norm = lin_norm / win_scale
    q25_lin = np.nan_to_num(_safe_nanq(lin_norm, 25, axis=1))
    exc_lin = np.zeros((N, B), dtype=np.float64)
    for i in range(N):
        valid_i = np.where(mok[i])[0]
        ord_i = valid_i[np.argsort(bb_db[i, valid_i])]
        top_i = ord_i[-min(3, len(ord_i)):]
        loud_spec = np.mean(lin_norm[i, top_i], axis=0)
        floor_i = np.maximum(q25_lin[i] * 1e-3, 1e-9)
        exc_lin[i] = np.maximum(loud_spec - q25_lin[i], floor_i)

    exc_log = np.log10(exc_lin)
    exc_log_c = exc_log - exc_log.mean(1, keepdims=True)
    exc_unit = exc_log_c / np.maximum(np.linalg.norm(exc_log_c, axis=1, keepdims=True), 1e-9)
    add(np.log10(np.maximum(exc_lin[:, 9:17].sum(1), 1e-30) / np.maximum(exc_lin[:, :9].sum(1), 1e-30)), "exc_mid_lo_log")
    add(np.log10(np.maximum(exc_lin[:, 17:].sum(1), 1e-30) / np.maximum(exc_lin[:, :9].sum(1), 1e-30)), "exc_hi_lo_log")
    add(np.polyfit(LOGF, exc_log.T, 1)[0], "exc_lin_slope")

    F_base = np.concatenate(feats, axis=1).astype(np.float32)
    cache = {"lin_norm": lin_norm, "mok": mok, "exc_unit": exc_unit}
    return F_base, names, cache


def extract_dict_features(cache, dicts):
    """Compute fold-specific NMF & VTUAD cosine features cleanly from cached normalized arrays."""
    lin_norm, mok, exc_unit = cache["lin_norm"], cache["mok"], cache["exc_unit"]
    nmf_mat, nmf_names = _batched_guided_nmf(lin_norm, mok, dicts)
    v_cos = exc_unit @ dicts["V_log"].T
    b_cos = exc_unit @ dicts["B_log"].T
    v_max = v_cos.max(1)
    v_top3 = np.sort(v_cos, 1)[:, -3:].mean(1)
    b_max = b_cos.max(1)
    cos_mat = np.column_stack([v_max, v_top3, b_max, v_max - b_max]).astype(np.float32)
    cos_names = ["vtuad_cos_max", "vtuad_cos_top3", "bg_cos_max", "vtuad_minus_bg_cos"]
    return np.hstack([nmf_mat, cos_mat]), nmf_names + cos_names


def extract_features_v2(X, dicts=None):
    F_base, names_base, cache = extract_base_features(X)
    if dicts is None:
        return F_base, names_base
    F_dict, names_dict = extract_dict_features(cache, dicts)
    return np.hstack([F_base, F_dict]), names_base + names_dict
