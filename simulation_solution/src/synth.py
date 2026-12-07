"""Generate a labelled synthetic training set: real SA backgrounds + controlled passage additions.

usage: python synth.py OUT.npz N SEED [--refs refs.npz] [--p_param 0.3] [--p_zero 0.35] [--lo -25 --hi 15]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('n', type=int); ap.add_argument('seed', type=int)
ap.add_argument('--pool', default=f'{WORK}/cache/bg_pool.npz')
ap.add_argument('--refs', default=None, help='npz with recorded passage minute series (object array "refs", "group")')
ap.add_argument('--p_param', type=float, default=1.0, help='share of additions from the parametric simulator')
ap.add_argument('--p_zero', type=float, default=0.35)
ap.add_argument('--lo', type=float, default=-25); ap.add_argument('--hi', type=float, default=15)
ap.add_argument('--bgw', default=None, help='npy of per-pool-window vesselness; busy windows are over-sampled')
ap.add_argument('--bgw_gain', type=float, default=25.0)
ap.add_argument('--p_stitch', type=float, default=0.0)
ap.add_argument('--smooth_only', action='store_true', help='v1 parametric simulator: smooth whole-window passages')
ap.add_argument('--p_multi', default='1', help='comma probs for 1,2,3.. placements')
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
P = np.load(a.pool)
X, site = P['X'], P['site']
stations = np.unique(site)
by_station = {s: np.where(site == s)[0] for s in stations}

refs, ref_group, ref_clip = None, None, None
if a.refs:
    R = np.load(a.refs, allow_pickle=True)
    refs, ref_group, ref_clip = list(R['refs']), R['group'], R['clip']

ref_idx = None
bgw = None
if a.bgw:
    v = np.load(a.bgw); bgw = 1 + np.minimum(a.bgw_gain * (v / 0.3) ** 2, a.bgw_gain)
out_X, y, st, src, ratio, yall = vn.generate(X, site, a.n, rng, p_zero=a.p_zero, lo=a.lo, hi=a.hi, refs=refs, ref_group=ref_group, p_param=a.p_param, bg_weight=bgw, return_all=True,
                                            ref_clip=ref_clip, p_stitch=a.p_stitch, p_multi=[float(v) for v in a.p_multi.split(',')], smooth_only=a.smooth_only)
np.savez_compressed(a.out, X=out_X, y=y, site=st, src=src, ratio=ratio, yall=yall)
print('saved', a.out, out_X.shape, 'mean y', y.mean(), 'frac zero', (y == 0).mean())
