"""Held-out-station summary of a trained GBM from its saved out-of-fold predictions.

usage: python results_table.py TAG LABEL DATA1.npz [DATA2.npz ...]
Prints JSON: overall RMSE, constant-0.1 and constant-mean RMSE, RMSE per held-out fold and per station.
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
WORK = os.environ.get('VESSEL_WORK', '/tmp/work')  # caches, models and predictions
DATA = os.environ.get('VESSEL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))  # competition files
tag, label, files = sys.argv[1], sys.argv[2], sys.argv[3:]
y = np.concatenate([np.load(f)['yall'][:, vn.LABELS.index(label)] if 'yall' in np.load(f).files else np.load(f)['y'] for f in files])
site = np.concatenate([np.load(f)['site'] for f in files])
oof = np.load(f'{WORK}/preds/{tag}_oof.npy'); ev = np.isfinite(oof)
r = lambda p, m: float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))
fold_of = {1: 0, 5: 1, 13: 2, 2: 3, 6: 3, 4: 4, 3: 4, 7: 4, 9: 1, 10: 2}
fold = np.array([fold_of[int(s)] for s in site])
out = dict(tag=tag, label=label, n_eval=int(ev.sum()), rmse=r(oof, ev), const01=r(np.full_like(y, .1), ev),
           const_mean=r(np.full_like(y, y[ev].mean()), ev), label_mean=float(y[ev].mean()),
           folds={int(k): round(r(oof, ev & (fold == k)), 4) for k in range(5)},
           stations={int(s): round(r(oof, ev & (site == s)), 4) for s in np.unique(site)})
print(json.dumps(out))
