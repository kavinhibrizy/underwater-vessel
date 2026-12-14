"""Improved realistic passage & background simulator (sim_v2).

Covers all acoustic regimes observed in South African acoustics + VTUAD:
  - Bell-CPA short VTUAD passages (2-5 min, middle peak +3.5..+8.5 dB, 1-3 per window)
  - Stitched multi-segment VTUAD passages (4-12 min)
  - Smooth whole-window parametric CPA passages (sub02-style slow passages)
  - Test-realistic missingness (m01, m15 dominant, plus occasional random gaps)
  - Background domain randomisation (channel tilt/ripple) + realistic downward-dropout augmentation
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn

W, B = vn.W, vn.B
FOLD_OF = {1: 0, 5: 1, 9: 1, 10: 2, 13: 2, 2: 3, 6: 3, 3: 4, 4: 4, 7: 4}


def apply_missing_v2(x_db, rng):
    """Realistic missing-minute pattern: predominantly m01 (~41%) and m15 (~7%), rare interior."""
    x = x_db.copy()
    valid_mask = np.isfinite(x).all(1)
    n_valid = int(valid_mask.sum())
    if n_valid <= 11:
        return x
    u = rng.random()
    if u < 0.40 and valid_mask[0]:
        x[0] = np.nan
        if rng.random() < 0.01 and valid_mask[14]:
            x[14] = np.nan
    elif u < 0.44 and valid_mask[14]:
        x[14] = np.nan
    elif u < 0.46:
        avail = np.where(valid_mask)[0]
        if len(avail) > 11:
            x[rng.choice(avail)] = np.nan
    return x


def inject_bg_dropout(bg_db, rng):
    """Simulate natural recorder/surf downward dropouts (Bird Island / St Francis style: -8..-20 dB for 1-3 min)."""
    out = bg_db.copy()
    obs = np.isfinite(out).all(1)
    avail = np.where(obs)[0]
    if len(avail) < 5:
        return out
    k = int(rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15]))
    idx = rng.choice(avail, min(k, len(avail) - 3), replace=False)
    drop_db = rng.uniform(7.0, 20.0, size=(len(idx), 1))
    # Sometimes dropouts affect all bands, sometimes mostly low/mid bands
    if rng.random() < 0.55:
        band_w = np.linspace(1.0, 0.35, B)[None, :]
    else:
        band_w = np.ones((1, B))
    out[idx] = out[idx] - drop_db * band_w
    return out


def bell_cpa_place(ref_lin, rng, p_bell=0.85):
    """Place a 2-5 min (peaked at 3 min) CPA-bell modulated VTUAD segment in a 15-min window."""
    n = len(ref_lin)
    L = int(rng.choice([2, 3, 4, 5], p=[0.22, 0.58, 0.15, 0.05]))
    if n >= L:
        s0 = int(rng.integers(0, n - L + 1))
        seg = ref_lin[s0:s0 + L].copy()
    else:
        src = np.linspace(0, n - 1, L)
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, n - 1)
        fr = (src - lo)[:, None]
        seg = ref_lin[lo] * (1.0 - fr) + ref_lin[hi] * fr

    if rng.random() < p_bell and L >= 3:
        t = np.linspace(-1.0, 1.0, L)
        # Optional slight asymmetry in CPA peak timing
        shift = rng.uniform(-0.25, 0.25)
        peak_db = rng.uniform(3.5, 8.5)
        cpa_db = peak_db * np.maximum(0.0, 1.0 - ((t - shift) ** 2))
        seg = seg * vn.db2lin(cpa_db)[:, None]
    elif rng.random() < p_bell and L == 2:
        cpa_db = np.array([0.0, rng.uniform(-5.5, 5.5)])
        seg = seg * vn.db2lin(cpa_db)[:, None]

    # Small random minute-to-minute cavitation jitter
    seg = seg * vn.db2lin(rng.normal(0.0, 0.6, size=(L, 1)))
    pos = int(rng.integers(0, W - L + 1))
    out = np.zeros((W, B), dtype=np.float64)
    out[pos:pos + L] = seg
    out *= vn.db2lin(vn.random_channel(rng, tilt_sd=5.5, ripple_sd=2.0))[None, :]
    s = out.sum()
    return out / s if s > 0 else out


def generate_v2(pool_X, pool_site, n, rng, stations=None, refs=None, ref_group=None,
                ref_idx=None, ref_clip=None, p_zero=0.18, lo=-20.0, hi=16.0,
                p_bell_regime=0.70, p_stitch_regime=0.15, p_smooth_regime=0.15,
                p_multi=(0.45, 0.38, 0.17), p_bgchan=0.60, p_bg_dropout=0.14,
                label="minute", return_all=True):
    """Generate realistic multi-regime mixtures with strictly station- and hull-split validation."""
    stations = np.unique(pool_site) if stations is None else np.asarray(stations)
    by_station = {s: np.where(pool_site == s)[0] for s in stations}
    if refs is not None and ref_idx is None:
        ref_idx = np.arange(len(refs))

    p_multi = np.asarray(p_multi, dtype=float)
    p_multi /= p_multi.sum()

    nxt = vn.stitch_next(ref_group, ref_clip) if (refs is not None and ref_clip is not None) else None
    if nxt is not None:
        allowed = np.zeros(len(refs), bool)
        allowed[ref_idx] = True
        nxt = np.where((nxt >= 0) & allowed[np.maximum(nxt, 0)], nxt, -1)

    reg_probs = np.array([p_bell_regime, p_stitch_regime, p_smooth_regime], dtype=float)
    reg_probs /= reg_probs.sum()

    out_X = np.empty((n, W, B), np.float32)
    y = np.zeros(n, np.float32)
    yall = np.zeros((n, 4), np.float32)
    li = vn.LABELS.index(label)
    st = np.empty(n, np.int16)
    src = np.full(n, -1, np.int32)
    reg_id = np.full(n, -1, np.int8)  # -1 zero, 0 bell, 1 stitch, 2 smooth
    ratio = np.full(n, np.nan, np.float32)

    for i in range(n):
        s = stations[rng.integers(len(stations))]
        j = rng.integers(len(by_station[s]))
        bg = pool_X[by_station[s][j]].astype(np.float64)
        st[i] = s
        bg = apply_missing_v2(bg, rng)
        if rng.random() < p_bgchan:
            bg = bg + vn.random_channel(rng, 4.0, 1.5)[None, :] + rng.normal(0.0, 3.0)
        if rng.random() < p_bg_dropout:
            bg = inject_bg_dropout(bg, rng)

        if rng.random() < p_zero:
            out_X[i] = bg
            continue

        reg = int(rng.choice(3, p=reg_probs)) if refs is not None else 2
        reg_id[i] = reg
        shape = np.zeros((W, B), dtype=np.float64)
        g = -2

        if reg == 2:
            # Smooth whole-window passage (covers distant/slow passages)
            shape, _ = vn.parametric_passage(rng, smooth_only=True)
            r = rng.uniform(max(lo, -28.0), min(hi, 10.0))
        elif reg == 1:
            # Stitched / medium VTUAD passage (covers 4-12 min passages)
            n_place = 1 + int(rng.choice(len(p_multi), p=p_multi))
            for pi in range(n_place):
                if rng.random() < 0.15:
                    sh, _ = vn.parametric_passage(rng, smooth_only=False)
                    gi = -2
                else:
                    k = ref_idx[rng.integers(len(ref_idx))]
                    gi = int(ref_group[k])
                    ref = vn.stitched_ref(refs, nxt, k, rng, 0.7)
                    sh = vn.place_reference(ref, rng)
                shape += sh * (vn.db2lin(rng.normal(0.0, 4.0)) if pi else 1.0)
                if pi == 0 or gi >= 0:
                    g = gi if g == -2 else g
            shape /= shape.sum()
            r = rng.uniform(lo, hi)
        else:
            # Bell-CPA short VTUAD passages (1-3 bursts, 2-5 min)
            n_place = 1 + int(rng.choice(len(p_multi), p=p_multi))
            for pi in range(n_place):
                if rng.random() < 0.10:
                    sh, _ = vn.parametric_passage(rng, smooth_only=False)
                    gi = -2
                else:
                    k = ref_idx[rng.integers(len(ref_idx))]
                    gi = int(ref_group[k])
                    sh = bell_cpa_place(refs[k], rng, p_bell=0.86)
                shape += sh * (vn.db2lin(rng.normal(0.0, 4.5)) if pi else 1.0)
                if pi == 0 or gi >= 0:
                    g = gi if g == -2 else g
            shape /= shape.sum()
            r = rng.uniform(lo, hi)

        m, _, lv = vn.mix(bg, shape, r, variants=True)
        out_X[i] = m
        yall[i] = lv
        y[i] = lv[li]
        src[i] = g
        ratio[i] = r

    if return_all:
        return out_X, y, st, src, ratio, yall, reg_id
    return out_X, y, st, src, ratio
