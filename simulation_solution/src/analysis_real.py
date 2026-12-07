"""Apply held-out-station models to UNMODIFIED South African windows: station summary, map and example figures.

usage: python analysis_real.py GBM_TAG OUTDIR [--per_station 3000]
Each station is scored only by the fold model that never saw that station.
"""
import argparse, os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
import lightgbm as lgb
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

ap = argparse.ArgumentParser()
ap.add_argument('tag'); ap.add_argument('outdir'); ap.add_argument('--per_station', type=int, default=3000)
ap.add_argument('--pool', default=f'{WORK}/cache/bg_pool.npz')
ap.add_argument('--stations_csv', default=os.path.join(DATA, 'South_African_Real_Acoustics', 'stations.csv'))
ap.add_argument('--drop', default='median_db,level_mean_db')
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
P = np.load(a.pool); X, site, t0 = P['X'], P['site'], P['t0']
fold_of = {1: 0, 5: 1, 13: 2, 2: 3, 6: 3, 4: 4, 3: 4, 7: 4, 9: 1, 10: 2}
rng = np.random.default_rng(0)
rows, keepX, keepS, keepP = [], [], [], []
for s in np.unique(site):
    idx = np.where(site == s)[0]
    # non-overlapping: keep windows whose start is on a 15-minute boundary of the recorder grid where possible
    idx = idx[np.argsort(t0[idx])][::3]
    idx = np.sort(rng.choice(idx, min(a.per_station, len(idx)), replace=False))
    F, names = vn.features(X[idx]); keep = [i for i, n in enumerate(names) if n not in a.drop.split(',')]
    m = lgb.Booster(model_file=f'{WORK}/models/{a.tag}_f{fold_of[int(s)]}.txt')
    p = np.clip(m.predict(F[:, keep]), 0, 1)
    phys = np.clip(F[:, names.index('phys_share_q20')], 0, 1)
    unit = 10**9 if t0.max() > 1e15 else 10**3  # ns or ms
    day = t0[idx] // (86400 * unit)
    # day-block bootstrap for the mean (windows within a day are not independent)
    ud = np.unique(day); boots = []
    for _ in range(500):
        pick = rng.choice(ud, len(ud), replace=True)
        boots.append(np.concatenate([p[day == d] for d in pick]).mean())
    rows.append(dict(station=int(s), n_windows=len(idx), n_days=len(ud), mean_pred=p.mean(), ci_lo=np.percentile(boots, 2.5),
                     ci_hi=np.percentile(boots, 97.5), median_pred=np.median(p), frac_gt_0p2=(p > 0.2).mean(),
                     mean_received_floor_baseline=phys.mean()))
    keepX.append(X[idx]); keepS.append(np.full(len(idx), s)); keepP.append(p)
df = pd.DataFrame(rows)
st = pd.read_csv(a.stations_csv)
st['station'] = st['site'].str.split().str[0].astype(int)
df = df.merge(st[['station', 'site_name', 'latitude_candidate', 'longitude_candidate']], on='station')
df.to_csv(os.path.join(a.outdir, 'real_station_summary.csv'), index=False)
print(df.round(3).to_string())

# Map: relative proxy, station coordinates approximate
fig, ax = plt.subplots(figsize=(7.5, 3.6))
sc = ax.scatter(df.longitude_candidate, df.latitude_candidate, c=df.mean_pred, s=40 + 400 * df.frac_gt_0p2, cmap='viridis',
                vmin=0, vmax=max(0.3, df.mean_pred.max()), edgecolor='k')
for _, r in df.iterrows():
    ax.annotate(f"{r.site_name}\n{r.mean_pred:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]", (r.longitude_candidate, r.latitude_candidate),
                textcoords='offset points', xytext=(6, 4), fontsize=6.5)
cb = plt.colorbar(sc, ax=ax); cb.set_label('mean predicted vessel-like share (relative proxy)')
ax.set_xlabel('longitude (deg E)'); ax.set_ylabel('latitude (deg)'); ax.set_xlim(17, 34); ax.set_ylim(-35, -28)
ax.set_title('Unmodified SA windows scored by held-out-station model (marker size = share of windows > 0.2)', fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(a.outdir, 'map_station_proxy.pdf')); fig.savefig(os.path.join(a.outdir, 'map_station_proxy.png'), dpi=150)

# Examples: highest and lowest predicted real windows
Xa = np.concatenate(keepX); Sa = np.concatenate(keepS); Pa = np.concatenate(keepP)
order = np.argsort(Pa)
pick = list(order[-3:][::-1]) + list(order[len(order) // 2: len(order) // 2 + 1]) + list(order[:2])
fig, axs = plt.subplots(2, 3, figsize=(9, 5), sharey=True)
for axx, i in zip(axs.ravel(), pick):
    im = axx.imshow(Xa[i].T, origin='lower', aspect='auto', cmap='magma')
    axx.set_title(f'station {Sa[i]}  pred {Pa[i]:.2f}', fontsize=8)
    axx.set_yticks([0, 6, 12, 18, 24]); axx.set_yticklabels([f'{vn.FREQS[k]:.0f}' for k in [0, 6, 12, 18, 24]], fontsize=7)
    axx.set_xlabel('minute', fontsize=7); plt.colorbar(im, ax=axx, fraction=0.04).set_label('dB (export)', fontsize=6)
axs[0, 0].set_ylabel('band centre (Hz)', fontsize=7); axs[1, 0].set_ylabel('band centre (Hz)', fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(a.outdir, 'real_examples.pdf')); fig.savefig(os.path.join(a.outdir, 'real_examples.png'), dpi=150)
print('saved figures to', a.outdir)
