"""Compare GBM, CNN and blends on the same held-out-station validation sets; pick a blend weight.

usage: python ens_eval.py GBM_TAG NN_TAG --folds 0,1 [--p_zero 0.5 --lo -30 --hi 10] [--refs refs.npz --p_param 0.3]
Validation sets are regenerated exactly as in train_nn_online.py (seed 999 + fold).
"""
import argparse, os, sys, json
import numpy as np, torch, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
from nnlib import prep, Net, predict
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

ap = argparse.ArgumentParser()
ap.add_argument('gbm'); ap.add_argument('nn'); ap.add_argument('--folds', default='0,1')
ap.add_argument('--pool', default=f'{WORK}/cache/bg_pool.npz')
ap.add_argument('--p_zero', type=float, default=0.5); ap.add_argument('--lo', type=float, default=-30); ap.add_argument('--hi', type=float, default=10)
ap.add_argument('--refs', default=None); ap.add_argument('--p_param', type=float, default=1.0)
ap.add_argument('--drop', default='median_db,level_mean_db')
a = ap.parse_args()
P = np.load(a.pool); PX, PS = P['X'], P['site']
refs = ref_group = None
if a.refs:
    R = np.load(a.refs, allow_pickle=True); refs, ref_group = list(R['refs']), R['group']
fold_of = {1: 0, 5: 1, 13: 2, 2: 3, 6: 3, 4: 4, 3: 4, 7: 4, 9: 1, 10: 2}
stations = np.unique(PS)
allp, ally = {'gbm': [], 'nn': [], 'phys': []}, []
for k in [int(v) for v in a.folds.split(',')]:
    va_st = [s for s in stations if fold_of[int(s)] == k]
    va_refs = None if refs is None else np.where(np.asarray(ref_group) % 5 == k)[0]
    Xv, yv, *_ = vn.generate(PX, PS, 20000, np.random.default_rng(999 + k), stations=va_st, ref_idx=va_refs,
                             p_zero=a.p_zero, lo=a.lo, hi=a.hi, refs=refs, ref_group=ref_group, p_param=a.p_param)
    F, names = vn.features(Xv); keep = [i for i, n in enumerate(names) if n not in a.drop.split(',')]
    g = np.clip(lgb.Booster(model_file=f'{WORK}/models/{a.gbm}_f{k}.txt').predict(F[:, keep]), 0, 1)
    m = Net(); m.load_state_dict(torch.load(f'{WORK}/models/{a.nn}_f{k}.pt')); n = predict(m, prep(Xv))
    allp['gbm'].append(g); allp['nn'].append(n); allp['phys'].append(np.clip(F[:, names.index('phys_share_q20')], 0, 1)); ally.append(yv)
    r = lambda p: float(np.sqrt(np.mean((p - yv) ** 2)))
    print(f'fold {k}: const0.1 {r(np.full_like(yv, .1)):.4f} phys {r(allp["phys"][-1]):.4f} gbm {r(g):.4f} nn {r(n):.4f} '
          + ' '.join(f'w{w:.1f} {r(w * n + (1 - w) * g):.4f}' for w in np.arange(0.3, 1.01, 0.1)))
y = np.concatenate(ally); G = np.concatenate(allp['gbm']); N = np.concatenate(allp['nn'])
ws = np.arange(0, 1.01, 0.05); sc = [np.sqrt(np.mean((w * N + (1 - w) * G - y) ** 2)) for w in ws]
print(json.dumps({'best_w_nn': float(ws[int(np.argmin(sc))]), 'rmse': float(min(sc)), 'gbm': float(sc[0]), 'nn': float(sc[-1])}))
