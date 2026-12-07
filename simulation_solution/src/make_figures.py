"""Write-up figures: test-domain burstiness and the station map with uncertainty.

usage: python make_figures.py TEST.csv STATION_SUMMARY.csv SYNTH.npz OUTDIR
Test inputs are only summarised (fixed per-window statistic); nothing is fitted to them.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

test_csv, summ_csv, synth, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TXT, TXT2 = '#191919', '#666666'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': TXT2, 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

# ---- Figure: temporal variability of the 3.2 kHz band (band index 20) ----
T = pd.read_csv(test_csv, dtype={'ID': str}); XT = T.drop(columns='ID').to_numpy(np.float64).reshape(-1, 15, 25)
P = np.load(f'{WORK}/cache/bg_pool.npz'); rng = np.random.default_rng(0)
XP = P['X'][rng.choice(len(P['X']), 20000, replace=False)].astype(np.float64)
S = np.load(synth); XS = S['X'][:20000].astype(np.float64)
sd = lambda X: np.clip(np.nanstd(X[:, :, 20], 1), 0.05, None)
bins = np.logspace(np.log10(0.05), np.log10(40), 50)
fig, ax = plt.subplots(figsize=(5.6, 2.2))
for v, c, lab in [(sd(XP), ORANGE, 'released SA archive (no additions)'), (sd(XS), AQUA, 'synthetic training mixtures (v9)'), (sd(XT), BLUE, 'test windows')]:
    w = np.ones_like(v) / len(v)
    ax.hist(v, bins=bins, weights=w, histtype='step', lw=2, color=c, label=f'{lab}: median {np.median(v):.1f} dB')
ax.set_xscale('log'); ax.set_xlabel('temporal SD of the 3.2 kHz band within a window (dB)'); ax.set_ylabel('fraction of windows')
ax.legend(loc='upper left', fontsize=7)
fig.tight_layout(); fig.savefig(f'{out}/burstiness.pdf'); fig.savefig(f'{out}/burstiness.png', dpi=200); plt.close(fig)

# ---- Figure: station map (relative proxy) with day-block bootstrap intervals ----
d = pd.read_csv(summ_csv).sort_values('mean_pred')
cmap = plt.get_cmap('Blues'); norm = plt.Normalize(0, max(0.25, d.mean_pred.max()))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={'width_ratios': [1.5, 1]})
a1.scatter(d.longitude_candidate, d.latitude_candidate, s=40 + 400 * d.frac_gt_0p2, c=cmap(norm(d.mean_pred)), edgecolor=TXT2, lw=0.6, zorder=3)
offs = {'St Croix': (-6, 10), 'Bird Island': (9, 3), 'Riy Banks': (10, -7), 'Cape Recife': (2, -17), 'St Francis': (-52, 7),
        'Sea Point': (-8, 8), 'Fish Hoek': (6, -9), 'Richards Bay': (-62, 6), 'Durban': (7, 3), 'Saldanha Bay': (7, 4)}
for _, r in d.iterrows():
    dx, dy = offs.get(r.site_name, (6, 4))
    a1.annotate(r.site_name, (r.longitude_candidate, r.latitude_candidate), xytext=(dx, dy), textcoords='offset points', fontsize=6.5, color=TXT)
a1.set_xlabel('longitude (°E, approximate)'); a1.set_ylabel('latitude (°)'); a1.set_xlim(17, 33.5); a1.set_ylim(-35, -28.3)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=a1, fraction=0.04, pad=0.04); cb.set_label('mean predicted share', fontsize=7)
a1.set_title('marker size = share of windows above 0.2', fontsize=7, color=TXT2)
y = np.arange(len(d))
a2.errorbar(d.mean_pred, y, xerr=[d.mean_pred - d.ci_lo, d.ci_hi - d.mean_pred], fmt='o', ms=4, color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=0)
a2.set_yticks(y); a2.set_yticklabels([f'{n} ({k} d)' for n, k in zip(d.site_name, d.n_days)], fontsize=6.5)
a2.set_xlabel('mean predicted share, 95% day-block CI'); a2.set_xlim(0, None)
a2.grid(axis='x', color='#e6e6e6', lw=0.6); a2.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f'{out}/map_station_proxy.pdf'); fig.savefig(f'{out}/map_station_proxy.png', dpi=200); plt.close(fig)
print('saved', out)
