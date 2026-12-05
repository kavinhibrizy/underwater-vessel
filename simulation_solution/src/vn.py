"""Core library: passage simulation, mixing, labels and features for the Underwater Vessel Noise Challenge.

All mixing is done in linear energy (10**(dB/10)). Windows are (15 minutes, 25 bands).
"""
import numpy as np

FREQS = 10.0 ** (1.5 + 0.1 * np.arange(25))  # 31.6 Hz ... 7943 Hz
LOGF = np.log10(FREQS)
W, B = 15, 25


def db2lin(x):
    return np.power(10.0, np.asarray(x, np.float64) / 10.0)


def lin2db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-30))


# ----------------------------------------------------------------------------------------------
# Parametric vessel passages (fallback / augmentation when no recorded passages are available)
# ----------------------------------------------------------------------------------------------

def _source_spectrum(rng, smooth_only=False):
    """Relative source level (dB) per band for a random vessel class."""
    if smooth_only:  # 'v1' simulator: distant/moderate passages only
        kind = rng.choice(['large', 'medium', 'small', 'stationary'], p=[0.35, 0.35, 0.2, 0.1])
    else:
        kind = rng.choice(['large', 'medium', 'small', 'stationary', 'close'], p=[0.2, 0.2, 0.15, 0.05, 0.4])
    if kind == 'close':  # close pass of a vessel: broadband, cavitation-dominated, flat-ish spectrum
        fpk, slope_hi, slope_lo = 10 ** rng.uniform(1.8, 3.4), rng.uniform(2, 14), rng.uniform(0, 10)
    elif kind == 'large':
        fpk, slope_hi, slope_lo = 10 ** rng.uniform(1.6, 2.2), rng.uniform(15, 28), rng.uniform(0, 12)
    elif kind == 'medium':
        fpk, slope_hi, slope_lo = 10 ** rng.uniform(1.9, 2.7), rng.uniform(12, 24), rng.uniform(3, 15)
    elif kind == 'small':
        fpk, slope_hi, slope_lo = 10 ** rng.uniform(2.5, 3.4), rng.uniform(8, 22), rng.uniform(8, 25)
    else:
        fpk, slope_hi, slope_lo = 10 ** rng.uniform(1.7, 2.8), rng.uniform(8, 20), rng.uniform(0, 15)
    d = LOGF - np.log10(fpk)
    s = np.where(d > 0, -slope_hi * d, slope_lo * d)
    # smooth random ripple + a few tonal / machinery bumps
    ripple = np.convolve(rng.normal(0, 2.0, B + 4), np.ones(5) / 5, mode='valid')
    s = s + ripple
    for _ in range(rng.integers(0, 4)):
        k = rng.integers(0, 14)
        s[k] += rng.uniform(2, 10)
    return s, kind


def _absorption_db_per_km(f):
    """Thorp-like absorption, dB/km (f in Hz)."""
    fk = f / 1000.0
    return 0.11 * fk**2 / (1 + fk**2) + 44 * fk**2 / (4100 + fk**2) + 2.75e-4 * fk**2 + 0.003


def parametric_passage(rng, smooth_only=False):
    """Return (15, 25) linear energy of one passage with arbitrary overall gain, plus a kind label.
    smooth_only: no close passes and no finite clips (whole-window smooth CPA passages, 'v1' simulator)."""
    s, kind = _source_spectrum(rng, smooth_only)
    sub = 6  # sub-minute samples
    t = (np.arange(W * sub) + 0.5) / sub  # minutes
    if kind == 'stationary':
        r = np.full_like(t, rng.uniform(0.3, 5.0))
        env = 1 + rng.uniform(0, 0.5) * np.sin(2 * np.pi * t / rng.uniform(5, 30) + rng.uniform(0, 6.3))
        env_db = 10 * np.log10(np.maximum(env, 0.05))
    else:
        if kind == 'close':
            cpa = 10 ** rng.uniform(np.log10(0.01), np.log10(0.4)); v = rng.uniform(0.15, 0.7)
        else:
            cpa = 10 ** rng.uniform(np.log10(0.1), np.log10(6.0))  # km
            v = rng.uniform(0.07, 0.65)  # km/min (~2-21 kn)
        tc = rng.uniform(-12, 27)
        r = np.sqrt(cpa**2 + (v * (t - tc)) ** 2)
        env_db = np.zeros_like(t)
        # occasional speed change / manoeuvre
        if rng.random() < 0.2:
            env_db += np.where(t > rng.uniform(0, 15), rng.uniform(-6, 6), 0)
    n_spread = rng.uniform(13, 20)
    tl = n_spread * np.log10(np.maximum(r, 0.05) * 1000)[:, None] + _absorption_db_per_km(FREQS)[None, :] * r[:, None]
    # Lloyd-mirror / shallow-water low-frequency cut, stronger with range
    fc = 10 ** rng.uniform(1.3, 2.4)
    lf = np.where(FREQS < fc, -rng.uniform(5, 20) * np.log10(fc / FREQS), 0.0)
    L = s[None, :] + lf[None, :] - tl + env_db[:, None]
    lin = db2lin(L).reshape(W, sub, B).mean(1)
    if not smooth_only and rng.random() < 0.6:  # recorded references are finite clips: added energy only inside the clip
        Lc = int(rng.integers(1, 11)); st = int(rng.integers(-Lc + 1, W))
        keep = np.zeros(W, bool); keep[max(st, 0):min(st + Lc, W)] = True
        if not keep.any():
            keep[rng.integers(0, W)] = True
        lin = lin * keep[:, None]
    # reference recordings contain some ambient of their own
    if rng.random() < 0.7:  # reference clips carry some ambient of their own (only where the clip exists)
        amb = db2lin(rng.uniform(-35, -10) - 12 * (LOGF - 1.5)) * lin.sum(1).max()
        lin = lin + amb[None, :] * (lin.sum(1) > 0)[:, None]
    return lin / lin.sum(), kind


# ----------------------------------------------------------------------------------------------
# Generic time trajectories for recorded passages (minute series of arbitrary length)
# ----------------------------------------------------------------------------------------------

def place_reference(ref_lin, rng):
    """Take a (n_min, 25) recorded passage and produce a (15, 25) contribution.

    Random crop/offset (passage may be partly outside the window), optional time stretch,
    optional time reversal, smooth random channel (spectral tilt + ripple).
    """
    n = len(ref_lin)
    out = np.zeros((W, B))
    # time stretch by resampling along minutes
    if rng.random() < 0.5 and n >= 3:
        factor = rng.uniform(0.6, 1.8)
        m = max(2, int(round(n * factor)))
        src = np.linspace(0, n - 1, m)
        lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, n - 1); fr = (src - lo)[:, None]
        ref_lin = ref_lin[lo] * (1 - fr) + ref_lin[hi] * fr
        n = m
    if rng.random() < 0.5:
        ref_lin = ref_lin[::-1]
    # offset: window start relative to reference start
    off = rng.integers(-W + 3, max(n - 3, -W + 4))
    for i in range(W):
        j = off + i
        if 0 <= j < n:
            out[i] = ref_lin[j]
    if out.sum() <= 0:
        out[rng.integers(0, W)] = ref_lin[rng.integers(0, n)]
    out *= db2lin(random_channel(rng))[None, :]
    return out / out.sum()


def random_channel(rng, tilt_sd=6.0, ripple_sd=2.0):
    tilt = rng.normal(0, tilt_sd) * (LOGF - LOGF.mean()) / (LOGF.max() - LOGF.min())
    ripple = np.convolve(rng.normal(0, ripple_sd, B + 6), np.ones(7) / 7, mode='valid')
    return tilt + ripple


# ----------------------------------------------------------------------------------------------
# Mixing and labels
# ----------------------------------------------------------------------------------------------

def label_variants(bg, a, obs):
    """Alternative definitions of the added share (bg, a: linear energy (15,25), obs: observed mask).
    energy: window total; minute: mean over observed minutes of per-minute shares;
    cell: mean over observed cells of per-cell shares; band: mean over bands of per-band window shares."""
    tot = bg + a
    mok = obs.all(1)
    e = a.sum() / tot.sum()
    m = (a.sum(1)[mok] / tot.sum(1)[mok]).mean()
    c = (a[obs] / tot[obs]).mean()
    b = (a.sum(0) / np.maximum(tot.sum(0), 1e-30)).mean()
    return np.array([e, m, c, b], np.float32)


LABELS = ['energy', 'minute', 'cell', 'band']


def mix(bg_db, add_shape, target_ratio_db, rng=None, variants=False):
    """bg_db: (15,25) dB with NaN rows. add_shape: (15,25) linear, sums to 1.
    target_ratio_db: added energy / background energy over observed cells, in dB (None = nothing added).
    Returns mixture dB (NaN preserved) and share label."""
    obs = np.isfinite(bg_db)
    bg = np.where(obs, db2lin(np.nan_to_num(bg_db)), 0.0)
    zero = np.zeros(4, np.float32)
    if target_ratio_db is None:
        return (bg_db.copy(), 0.0, zero) if variants else (bg_db.copy(), 0.0)
    E_bg = bg.sum()
    a = add_shape * obs
    if a.sum() <= 0:
        return (bg_db.copy(), 0.0, zero) if variants else (bg_db.copy(), 0.0)
    a = a / a.sum() * E_bg * 10 ** (target_ratio_db / 10)
    tot = bg + a
    mix_db = np.where(obs, lin2db(tot), np.nan)
    if variants:
        return mix_db, float(a.sum() / tot.sum()), label_variants(bg, a, obs)
    return mix_db, float(a.sum() / tot.sum())


def apply_missing(x_db, rng, p1=0.36, p2=0.006, p3=0.001):
    """Drop whole minutes to mimic the test format (about half the windows miss one minute)."""
    x = x_db.copy()
    already = int(np.isnan(x).all(1).sum())
    u = rng.random()
    k = 3 if u < p3 else 2 if u < p3 + p2 else 1 if u < p3 + p2 + p1 else 0
    k = max(0, k - already)
    if k:
        valid = np.where(np.isfinite(x).all(1))[0]
        x[rng.choice(valid, k, replace=False)] = np.nan
    return x


# ----------------------------------------------------------------------------------------------
# Features (fixed per-window transforms; no fitting on test data)
# ----------------------------------------------------------------------------------------------

def nanq(x, q, axis=1):
    """Fast NaN-aware percentile (linear interpolation) along an axis, via sorting."""
    x = np.moveaxis(np.asarray(x, np.float64), axis, -1)
    n = np.isfinite(x).sum(-1)
    s = np.sort(np.where(np.isfinite(x), x, np.inf), -1)
    pos = (np.maximum(n, 1) - 1) * q / 100.0
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, np.maximum(n - 1, 0)); fr = pos - lo
    vlo = np.take_along_axis(s, lo[..., None], -1)[..., 0]; vhi = np.take_along_axis(s, hi[..., None], -1)[..., 0]
    out = vlo * (1 - fr) + vhi * fr
    return np.where(n > 0, out, np.nan)


def features(X):
    """X: (N, 15, 25) dB with NaN. Returns (N, F) float32 and feature names."""
    X = np.asarray(X, np.float64)
    N = len(X)
    obs = np.isfinite(X)
    minute_ok = obs.all(2)
    nmin = minute_ok.sum(1).clip(1)
    lin = np.where(obs, db2lin(np.nan_to_num(X)), np.nan)
    feats, names = [], []

    def add(v, n):
        feats.append(np.asarray(v, np.float64).reshape(N, -1)); names.extend(n if isinstance(n, list) else [n])

    tot_band = np.nansum(lin, 1)  # (N,25)
    E = tot_band.sum(1)
    add(lin2db(E / nmin), 'level_mean_db')
    # physics floor estimates of added share
    for q in [0, 10, 20, 30, 50]:
        fl = nanq(lin, q, 1) if q else np.nanmin(lin, 1)
        share = 1 - (fl * nmin[:, None]).sum(1) / E
        add(share, f'phys_share_q{q}')
        add(1 - (fl * nmin[:, None]) / tot_band, [f'phys_band_share_q{q}_{b}' for b in range(B)]) if q in (0, 20) else None
    # band quantiles relative to window median level
    med_level = nanq(X.reshape(N, -1), 50, 1)[:, None]
    for q in [0, 25, 50, 75, 100]:
        v = nanq(X, q, 1) - med_level
        add(v, [f'bq{q}_{b}' for b in range(B)])
    add(med_level, 'median_db')
    # per-minute broadband and band-group totals
    groups = {'all': slice(0, 25), 'lo': slice(0, 9), 'mid': slice(9, 17), 'hi': slice(17, 25)}
    for g, sl in groups.items():
        m = lin2db(np.nansum(lin[:, :, sl], 2))
        m = np.where(minute_ok, m, np.nan)
        add(np.nanmax(m, 1) - np.nanmin(m, 1), f'{g}_range')
        add(np.nanstd(m, 1), f'{g}_std')
        mm = nanq(m, 50, 1)
        add(np.nanmax(m, 1) - mm, f'{g}_max_minus_med')
        add(mm - np.nanmin(m, 1), f'{g}_med_minus_min')
        srt = np.sort(np.where(np.isnan(m), np.inf, m), 1)
        srt = np.where(np.isinf(srt), np.nan, srt)
        add(srt - np.nanmin(m, 1)[:, None], [f'{g}_sorted_{i}' for i in range(W)])
        d1 = np.diff(m, axis=1)
        add(np.nanmean(np.abs(d1), 1), f'{g}_mean_abs_diff')
        # smoothness: big range with small minute-to-minute jumps suggests a passage
        add((np.nanmax(m, 1) - np.nanmin(m, 1)) / (np.nanmean(np.abs(d1), 1) + 0.1), f'{g}_range_over_jump')
        am = np.nanargmax(np.where(np.isnan(m), -np.inf, m), 1)
        add(np.minimum(am, W - 1 - am), f'{g}_argmax_edge_dist')
        # lag-1 autocorrelation
        mc = m - np.nanmean(m, 1, keepdims=True)
        num = np.nansum(mc[:, 1:] * mc[:, :-1], 1); den = np.nansum(mc**2, 1) + 1e-9
        add(num / den, f'{g}_ac1')
    # co-movement of bands: mean correlation of each band's minute series with broadband series
    bb = lin2db(np.nansum(lin, 2))
    Xc = X - np.nanmean(X, 1, keepdims=True)
    bc = (bb - np.nanmean(np.where(minute_ok, bb, np.nan), 1, keepdims=True))[:, :, None]
    bc = np.where(minute_ok[:, :, None], bc, np.nan)
    cor = np.nansum(Xc * bc, 1) / np.sqrt(np.nansum(Xc**2, 1) * np.nansum(bc**2, 1) + 1e-9)
    add(cor, [f'corr_bb_{b}' for b in range(B)])
    add(np.nanmean(cor, 1), 'corr_bb_mean')
    # excess spectrum shape (max-min per band) and its slope
    exc = np.nanmax(X, 1) - np.nanmin(X, 1)
    add(np.nanmean(exc, 1), 'excess_mean')
    add(np.polyfit(LOGF, np.nan_to_num(exc).T, 1)[0], 'excess_slope')
    spec = nanq(X, 50, 1)
    add(np.polyfit(LOGF, np.nan_to_num(spec).T, 1)[0], 'spec_slope')
    add(nmin, 'n_minutes')
    F = np.concatenate(feats, 1).astype(np.float32)
    return F, names


# ----------------------------------------------------------------------------------------------
# Batch generator (shared by synth.py and online NN training)
# ----------------------------------------------------------------------------------------------

def stitch_next(ref_group, ref_clip):
    """Index of the next consecutive clip of the same vessel (hull) for each reference, -1 if none.
    Consecutive VTUAD clip numbers of one hull are treated as segments of one recorded passage."""
    key = {(int(g), int(c)): i for i, (g, c) in enumerate(zip(ref_group, ref_clip))}
    return np.array([key.get((int(g), int(c) + 1), -1) for g, c in zip(ref_group, ref_clip)])


def stitched_ref(refs, nxt, k, rng, p_stitch):
    """Concatenate following segments of the same passage (with probability p_stitch per step),
    optionally separated by a short gap of zero added energy."""
    parts = [refs[k]]
    while nxt is not None and nxt[k] >= 0 and rng.random() < p_stitch:
        k = nxt[k]
        gap = rng.integers(0, 4) if rng.random() < 0.5 else 0
        if gap:
            parts.append(np.zeros((gap, B)))
        parts.append(refs[k])
    return np.concatenate(parts, 0)


def generate(pool_X, pool_site, n, rng, stations=None, p_zero=0.5, lo=-30.0, hi=10.0,
             refs=None, ref_group=None, ref_idx=None, p_param=1.0, p_bgchan=0.0, bg_weight=None, label='energy', return_all=False,
             ref_clip=None, p_stitch=0.0, p_multi=(1.0,), multi_sd=4.0, smooth_only=False):
    """Return X (n,15,25) float32 dB, y share, site, src (-1 none, -2 parametric, else ref group), ratio dB."""
    stations = np.unique(pool_site) if stations is None else np.asarray(stations)
    by_station = {s: np.where(pool_site == s)[0] for s in stations}
    cumw = None
    if bg_weight is not None:  # within-station sampling weights (e.g. to over-sample busy backgrounds)
        cumw = {s: np.cumsum(bg_weight[ix]) / bg_weight[ix].sum() for s, ix in by_station.items()}
    if refs is not None and ref_idx is None:
        ref_idx = np.arange(len(refs))
    p_multi = np.asarray(p_multi, float) / np.sum(p_multi)
    nxt = stitch_next(ref_group, ref_clip) if (refs is not None and ref_clip is not None and p_stitch > 0) else None
    if nxt is not None:  # never stitch across the train/validation vessel split
        allowed = np.zeros(len(refs), bool); allowed[ref_idx] = True
        nxt = np.where((nxt >= 0) & allowed[np.maximum(nxt, 0)], nxt, -1)
    out_X = np.empty((n, W, B), np.float32); y = np.zeros(n, np.float32); yall = np.zeros((n, 4), np.float32)
    li = LABELS.index(label)
    st = np.empty(n, np.int16); src = np.full(n, -1, np.int32); ratio = np.full(n, np.nan, np.float32)
    for i in range(n):
        s = stations[rng.integers(len(stations))]
        j = rng.integers(len(by_station[s])) if cumw is None else min(int(np.searchsorted(cumw[s], rng.random())), len(by_station[s]) - 1)
        bg = pool_X[by_station[s][j]].astype(np.float64)
        st[i] = s
        bg = apply_missing(bg, rng)
        if rng.random() < p_bgchan:  # domain randomisation: random recorder/channel response on the background
            bg = bg + random_channel(rng, 4.0, 1.5)[None, :] + rng.normal(0, 3)
        if rng.random() < p_zero:
            out_X[i] = bg; continue
        n_place = 1 + int(rng.choice(len(p_multi), p=p_multi)) if len(p_multi) > 1 else 1  # several passages in one window
        shape = np.zeros((W, B)); g = -2
        for pi in range(n_place):
            if refs is None or rng.random() < p_param:
                sh, _ = parametric_passage(rng, smooth_only); gi = -2
            else:
                k = ref_idx[rng.integers(len(ref_idx))]; gi = int(ref_group[k])
                ref = stitched_ref(refs, nxt, k, rng, p_stitch) if p_stitch > 0 else refs[k]
                sh = place_reference(ref, rng)
            shape += sh * (db2lin(rng.normal(0, multi_sd)) if pi else 1.0)
            if pi == 0 or gi >= 0:
                g = gi if g == -2 else g
        shape /= shape.sum()
        r = rng.uniform(lo, hi)
        m, lab, lv = mix(bg, shape, r, variants=True)
        out_X[i] = m; yall[i] = lv; y[i] = lv[li]; src[i] = g; ratio[i] = r
    if return_all:
        return out_X, y, st, src, ratio, yall
    return out_X, y, st, src, ratio
