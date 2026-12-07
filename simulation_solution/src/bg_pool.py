"""Build a pool of real South African 15-minute background windows.

Output: $VESSEL_WORK/cache/bg_pool.npz with
  X    float32 (N, 15, 25) band levels in dB, NaN where the minute is missing
  site int16 (N,) numeric station id, rec int16 (N,) recorder index, t0 int64 (N,) start (ns)
Rules: rows with dur < 55 s are treated as missing; windows need >= 11 valid minutes.
Windows slide with a 5-minute stride (start or end minute must be valid); at most 30k windows per recorder.
"""
import glob, os, sys
import numpy as np, pandas as pd
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, 'South_African_Real_Acoustics', 'acoustics')
OUT = sys.argv[2] if len(sys.argv) > 2 else f'{WORK}/cache/bg_pool.npz'
BANDS = ['31.6','39.8','50.1','63.1','79.4','100','125.9','158.5','199.5','251.2','316.2','398.1','501.2',
         '631','794.3','1000','1258.9','1584.9','1995.3','2511.9','3162.3','3981.1','5011.9','6309.6','7943.3']
COLS = ['TOL_' + b for b in BANDS]
W, MINVALID = 15, 11

Xs, sites, recs, t0s, rec_names = [], [], [], [], []
for f in sorted(glob.glob(os.path.join(SRC, '*.parquet'))):
    d = pd.read_parquet(f, columns=['site', 'recorder', 't', 'dur'] + COLS)
    site_id = int(str(d.site.iloc[0]).split()[0])
    d['tm'] = pd.to_datetime(d.t).dt.round('min')
    d = d[d.dur >= 55]
    for rec, g in d.groupby('recorder'):
        rec_names.append(f'{site_id}|{rec}')
        ri = len(rec_names) - 1
        g = g.drop_duplicates('tm').set_index('tm').sort_index()
        start = g.index[0].floor('15min')
        idx = pd.date_range(start, g.index[-1].ceil('15min'), freq='min', inclusive='left')
        a = g[COLS].reindex(idx).to_numpy(np.float32)
        STRIDE = 5
        valid = np.isfinite(a).all(1)
        starts = np.arange(0, len(a) - W + 1, STRIDE)
        cs = np.concatenate([[0], np.cumsum(valid)])
        nvalid = cs[starts + W] - cs[starts]
        starts = starts[(nvalid >= MINVALID) & valid[starts] | (nvalid >= MINVALID) & valid[starts + W - 1]]
        rng = np.random.default_rng(ri)
        if len(starts) > 30000:
            starts = np.sort(rng.choice(starts, 30000, replace=False))
        if len(starts) < 0.2 * len(g) / W:
            # duty-cycled recorder: build windows from consecutive observations instead of clock minutes
            a = g[COLS].to_numpy(np.float32)
            starts = np.arange(0, len(a) - W + 1, STRIDE)
            if len(starts) > 30000:
                starts = np.sort(rng.choice(starts, 30000, replace=False))
            idx = g.index
            print('   (duty-cycled: observation-sequence windows)')
        n = len(starts)
        a = np.stack([a[s:s + W] for s in starts]) if n else np.zeros((0, W, 25), np.float32)
        ok = np.isfinite(a).all(2).sum(1) >= MINVALID
        # drop rows with impossible values (sentinels)
        ok &= np.nanmin(np.where(np.isfinite(a), a, 999), axis=(1, 2)) > 0
        ok &= np.nanmax(np.where(np.isfinite(a), a, -999), axis=(1, 2)) < 200
        tt = idx.values[starts].astype('int64')
        Xs.append(a[ok]); sites += [site_id] * int(ok.sum()); recs += [ri] * int(ok.sum()); t0s.append(tt[ok])
        print(f'{site_id:>2} {rec:45s} windows={ok.sum():6d} of {n}', flush=True)

X = np.concatenate(Xs); site = np.array(sites, np.int16); rec = np.array(recs, np.int16); t0 = np.concatenate(t0s)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez_compressed(OUT, X=X, site=site, rec=rec, t0=t0, rec_names=np.array(rec_names))
print('pool', X.shape, 'missing-minute share', np.isnan(X).all(2).any(1).mean())
