"""Inference only: Test.csv -> submission CSV from saved models. No fitting on test inputs.

usage:
  python predict.py --test Test.csv --sample sample_submission.csv --out sub.csv \
      --models MODEL_DIR --gbm v7_min_gbm:0.4 --nn nnv7min_full:0.6

--gbm TAG:W   averages MODEL_DIR/TAG_f0..f4.txt (LightGBM), blend weight W
--nn  NAME:W  MODEL_DIR/NAME.pt (nnlib.Net), time-flip TTA, blend weight W
Weights are normalised to sum to 1. Output is clipped to [0, 1].
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files

ap = argparse.ArgumentParser()
ap.add_argument('--test', required=True); ap.add_argument('--sample', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--models', default=f'{WORK}/models')
ap.add_argument('--gbm', action='append', default=[]); ap.add_argument('--nn', action='append', default=[])
ap.add_argument('--save_npy', default=None)
a = ap.parse_args()

T = pd.read_csv(a.test, dtype={'ID': str})
cols = [c for c in T.columns if c != 'ID']
assert len(cols) == 375
XT = T[cols].to_numpy(np.float64).reshape(-1, 15, 25)  # minute-major: m00 bands, m01 bands, ...

preds, weights = [], []
if a.gbm:
    import lightgbm as lgb
    F, names = vn.features(XT)
    col = {n.replace('.', '_'): i for i, n in enumerate(names)}
    for spec in a.gbm:
        tag, w = spec.rsplit(':', 1)
        files = sorted(glob.glob(os.path.join(a.models, f'{tag}_f[0-9].txt')))
        assert files, f'no models for {tag}'
        ps = []
        for f in files:
            m = lgb.Booster(model_file=f)
            FT = F[:, [col[n] for n in m.feature_name()]]
            ps.append(np.clip(m.predict(FT), 0, 1))
        p = np.mean(ps, 0); preds.append(p); weights.append(float(w))
        print(f'gbm {tag}: {len(files)} folds, mean {p.mean():.4f}')
if a.nn:
    import torch, nnlib
    torch.set_num_threads(4)
    P = nnlib.prep(XT)
    for spec in a.nn:
        name, w = spec.rsplit(':', 1)
        m = nnlib.Net(); m.load_state_dict(torch.load(os.path.join(a.models, f'{name}.pt'), map_location='cpu'))
        p = nnlib.predict(m, P); preds.append(p); weights.append(float(w))
        print(f'nn {name}: mean {p.mean():.4f}')

w = np.array(weights) / np.sum(weights)
p = np.clip(np.sum([wi * pi for wi, pi in zip(w, preds)], 0), 0, 1)
if a.save_npy:
    np.save(a.save_npy, p)

sample = pd.read_csv(a.sample, dtype={'ID': str})
sub = pd.DataFrame({'ID': T['ID'], 'share_added_vessel': p, 'score_added_vessel': p})
sub = sample[['ID']].merge(sub, on='ID', how='left')
assert len(sub) == len(sample) and sub['ID'].is_unique and set(sub['ID']) == set(sample['ID'])
v = sub[['share_added_vessel', 'score_added_vessel']].to_numpy()
assert np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()
sub.to_csv(a.out, index=False)
print('wrote', a.out, len(sub), 'mean share', round(float(sub.share_added_vessel.mean()), 4))
