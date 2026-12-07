"""Train LightGBM on synthetic windows with station-grouped CV; report RMSE vs physics baseline.

usage: python train_gbm.py TRAIN.npz [TRAIN2.npz ...] --tag NAME [--test Test.csv] [--rounds 2000]
Writes $VESSEL_WORK/models/<tag>_*.txt and, with --test, $VESSEL_WORK/preds/<tag>_test.npy (mean over folds).
"""
import argparse, os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
import lightgbm as lgb
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

ap = argparse.ArgumentParser()
ap.add_argument('train', nargs='+'); ap.add_argument('--tag', required=True)
ap.add_argument('--test', default=None); ap.add_argument('--rounds', type=int, default=3000)
ap.add_argument('--folds', default='1,2,3,4,5,6,7,9,10,13', help='stations held out one at a time; groups merged per fold spec below')
ap.add_argument('--lr', type=float, default=0.05)
ap.add_argument('--drop', default='median_db,level_mean_db', help='comma list of features to drop (absolute level is uncalibrated)')
ap.add_argument('--label', default='energy', choices=vn.LABELS)
ap.add_argument('--groups', default='energy,spectral,temporal,misc', help='feature groups to use (ablations)')
a = ap.parse_args()
os.makedirs(f'{WORK}/models', exist_ok=True); os.makedirs(f'{WORK}/preds', exist_ok=True)

Xs, ys, ss, srcs = [], [], [], []
for f in a.train:
    D = np.load(f); Xs.append(D['X']); ys.append(D['yall'][:, vn.LABELS.index(a.label)] if 'yall' in D else D['y']); ss.append(D['site']); srcs.append(D['src'])
X = np.concatenate(Xs); y = np.concatenate(ys); site = np.concatenate(ss); src = np.concatenate(srcs)
t = time.time(); F, names = vn.features(X)
def group_of(n):
    """Feature groups for ablations: energy (floor-based received-energy share), spectral (band quantiles/slopes),
    temporal (per-minute broadband and band-group dynamics, band-broadband co-movement)."""
    if n.startswith('phys_'):
        return 'energy'
    if n.startswith(('bq', 'excess_', 'spec_')):
        return 'spectral'
    if n.startswith(('all_', 'lo_', 'mid_', 'hi_', 'corr_bb')):
        return 'temporal'
    return 'misc'
groups = a.groups.split(',')
keep = [i for i, n in enumerate(names) if n not in a.drop.split(',') and group_of(n) in groups]
phys_q0, phys_q20 = F[:, names.index('phys_share_q0')].copy(), F[:, names.index('phys_share_q20')].copy()
F = F[:, keep]; names = [names[i] for i in keep]
print('features', F.shape, f'{time.time()-t:.0f}s', flush=True)

# 5 folds of held-out stations (small stations grouped with others)
fold_of = {1: 0, 5: 1, 13: 2, 2: 3, 6: 3, 4: 4, 3: 4, 7: 4, 9: 1, 10: 2}
fold = np.array([fold_of[int(s)] for s in site])
params = dict(objective='regression', learning_rate=a.lr, num_leaves=127, min_data_in_leaf=50, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=4, seed=0)
oof = np.full(len(y), np.nan); models = []
for k in range(5):
    # recorded passages are also split by vessel (hull) group so validation uses unseen vessels
    ref_k = (src >= 0) & (src % 5 == k)
    tr = (fold != k) & ~ref_k
    va = (fold == k) & ((src < 0) | ref_k)
    dtr = lgb.Dataset(F[tr], y[tr], feature_name=[n.replace('.', '_') for n in names]); dva = lgb.Dataset(F[va], y[va], reference=dtr)
    m = lgb.train(params, dtr, a.rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = np.clip(m.predict(F[va], num_iteration=m.best_iteration), 0, 1)
    models.append(m); m.save_model(f'{WORK}/models/{a.tag}_f{k}.txt', num_iteration=m.best_iteration)
    rm = np.sqrt(np.mean((oof[va] - y[va]) ** 2))
    print(f'fold {k} stations {sorted(set(site[va].tolist()))} n={va.sum()} best_it={m.best_iteration} RMSE={rm:.4f}', flush=True)

evm = np.isfinite(oof)
print('evaluated rows', int(evm.sum()), 'of', len(y))
def rmse(p, idx=None):
    m = evm if idx is None else (evm & idx)
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))
phys = np.clip(phys_q0, 0, 1)
res = {'oof_rmse': rmse(oof), 'phys_q0_rmse': rmse(phys), 'phys_q20_rmse': rmse(np.clip(phys_q20, 0, 1)),
       'const_0.1_rmse': rmse(np.full_like(y, 0.1)), 'const_mean_rmse': rmse(np.full_like(y, y.mean()))}
for s in np.unique(site):
    res[f'oof_rmse_station_{s}'] = rmse(oof, site == s)
res['oof_rmse_zero'] = rmse(oof, y == 0); res['oof_rmse_pos'] = rmse(oof, y > 0)
print(json.dumps(res, indent=1))
np.save(f'{WORK}/preds/{a.tag}_oof.npy', oof)
imp = models[0].feature_importance('gain'); order = np.argsort(-imp)[:25]
print('top features:', [names[i] for i in order])

if a.test:
    import pandas as pd
    T = pd.read_csv(a.test, dtype={'ID': str})
    XT = T.drop(columns='ID').to_numpy(np.float64).reshape(-1, 15, 25)
    FT, _ = vn.features(XT); FT = FT[:, keep]
    pt = np.mean([np.clip(m.predict(FT, num_iteration=m.best_iteration), 0, 1) for m in models], 0)
    np.save(f'{WORK}/preds/{a.tag}_test.npy', pt)
    print('test pred mean', pt.mean(), 'frac<0.02', (pt < 0.02).mean())
