"""CNN trained on freshly generated mixtures every epoch (avoids memorising the background pool).

usage: python train_nn_online.py --tag NAME [--folds 0,1] [--full] [--test Test.csv] [--epochs 8] [--epoch_size 150000]
       [--p_zero 0.5 --lo -30 --hi 10] [--refs refs.npz --p_param 0.3]
"""
import argparse, os, sys, time, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
from nnlib import prep, Net, predict
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True); ap.add_argument('--test', default=None)
ap.add_argument('--pool', default=f'{WORK}/cache/bg_pool.npz')
ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--epoch_size', type=int, default=150000)
ap.add_argument('--folds', default='0,1'); ap.add_argument('--full', action='store_true'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--p_zero', type=float, default=0.5); ap.add_argument('--lo', type=float, default=-30); ap.add_argument('--hi', type=float, default=10)
ap.add_argument('--refs', default=None); ap.add_argument('--p_param', type=float, default=1.0)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--p_bgchan', type=float, default=0.0)
ap.add_argument('--smooth_only', action='store_true'); ap.add_argument('--p_stitch', type=float, default=0.0); ap.add_argument('--p_multi', default='1')
ap.add_argument('--label', default='energy'); ap.add_argument('--bgw', default=None); ap.add_argument('--bgw_gain', type=float, default=25.0)
a = ap.parse_args()
torch.manual_seed(a.seed); torch.set_num_threads(4)
P = np.load(a.pool); PX, PS = P['X'], P['site']
refs = ref_group = ref_clip = None
if a.refs:
    R = np.load(a.refs, allow_pickle=True); refs, ref_group, ref_clip = list(R['refs']), R['group'], R['clip']
fold_of = {1: 0, 5: 1, 13: 2, 2: 3, 6: 3, 4: 4, 3: 4, 7: 4, 9: 1, 10: 2}
gen_kw = dict(p_zero=a.p_zero, lo=a.lo, hi=a.hi, refs=refs, ref_group=ref_group, p_param=a.p_param, label=a.label,
              ref_clip=ref_clip, p_stitch=a.p_stitch, p_multi=[float(v) for v in a.p_multi.split(',')], smooth_only=a.smooth_only)
bgw = None
if a.bgw:
    _v = np.load(a.bgw); bgw = 1 + np.minimum(a.bgw_gain * (_v / 0.3) ** 2, a.bgw_gain)
gen_kw['bg_weight'] = bgw
train_kw = dict(gen_kw, p_bgchan=a.p_bgchan)


def ref_split(k):
    """Recorded passages are split by group too: fold k holds out groups with hash % 5 == k."""
    if refs is None:
        return None, None
    g = np.asarray(ref_group)
    return np.where(g % 5 != k)[0], np.where(g % 5 == k)[0]


def fit(train_st, k, Xva=None, yva=None):
    m = Net(); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4)
    bs = 512; spe = a.epoch_size // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe)
    tr_refs, _ = ref_split(k)
    for ep in range(a.epochs):
        t = time.time()
        rng = np.random.default_rng(a.seed * 1000 + ep + 17 * (k + 1))
        X, y, *_ = vn.generate(PX, PS, a.epoch_size, rng, stations=train_st, ref_idx=tr_refs, **train_kw)
        Xt, yt = torch.from_numpy(prep(X)), torch.from_numpy(y)
        tg = time.time() - t
        m.train(); perm = torch.randperm(len(y)); tl = 0
        for i in range(spe):
            idx = perm[i * bs:(i + 1) * bs]; xb = Xt[idx]
            if rng.random() < 0.5:
                xb = torch.flip(xb, [2])
            loss = ((m(xb) - yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tl += loss.item()
        msg = f'  ep{ep} gen={tg:.0f}s train_rmse={np.sqrt(tl / spe):.4f} {time.time() - t:.0f}s'
        if Xva is not None:
            p = predict(m, Xva); msg += f' val_rmse={np.sqrt(np.mean((p - yva) ** 2)):.4f}'
        print(msg, flush=True)
    return m


os.makedirs(f'{WORK}/preds', exist_ok=True); os.makedirs(f'{WORK}/models', exist_ok=True)
stations = np.unique(PS); res = {}; models = []
for k in [int(v) for v in a.folds.split(',') if v != '']:
    va_st = [s for s in stations if fold_of[int(s)] == k]; tr_st = [s for s in stations if fold_of[int(s)] != k]
    _, va_refs = ref_split(k)
    Xv, yv, *_ = vn.generate(PX, PS, 20000, np.random.default_rng(999 + k), stations=va_st, ref_idx=va_refs, **gen_kw)
    print(f'fold {k} val stations {va_st}', flush=True)
    m = fit(tr_st, k, prep(Xv), yv)
    p = predict(m, prep(Xv)); res[f'fold{k}'] = float(np.sqrt(np.mean((p - yv) ** 2)))
    torch.save(m.state_dict(), f'{WORK}/models/{a.tag}_f{k}.pt'); models.append(m)
print(json.dumps(res))
if a.full:
    print('full model', flush=True)
    m = fit(stations, -1); torch.save(m.state_dict(), f'{WORK}/models/{a.tag}_full.pt'); models = [m]
if a.test:
    import pandas as pd
    T = pd.read_csv(a.test, dtype={'ID': str})
    XT = prep(T.drop(columns='ID').to_numpy(np.float32).reshape(-1, 15, 25))
    pt = np.mean([predict(m, XT) for m in models], 0)
    np.save(f'{WORK}/preds/{a.tag}_test.npy', pt); print('test pred mean', float(pt.mean()))
