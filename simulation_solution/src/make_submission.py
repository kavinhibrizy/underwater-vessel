"""Write a validated Zindi submission from a saved test prediction.

usage: python make_submission.py PRED.npy SAMPLE.csv OUT.csv [--score PRED_SCORE.npy]
"""
import argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('pred'); ap.add_argument('sample'); ap.add_argument('out'); ap.add_argument('--score', default=None)
ap.add_argument('--test', default=None, help='Test.csv, to check the ID order the prediction was made in')
a = ap.parse_args()
sample = pd.read_csv(a.sample, dtype={'ID': str})
p = np.clip(np.load(a.pred).astype(float), 0, 1)
ids = pd.read_csv(a.test, dtype={'ID': str}, usecols=['ID'])['ID'] if a.test else sample['ID']
sub = pd.DataFrame({'ID': ids, 'share_added_vessel': p})
sc = np.clip(np.load(a.score).astype(float), 0, 1) if a.score else p
sub['score_added_vessel'] = sc
sub = sample[['ID']].merge(sub, on='ID', how='left')
assert sub.columns.tolist() == ['ID', 'share_added_vessel', 'score_added_vessel']
assert len(sub) == len(sample) and sub['ID'].is_unique and set(sub['ID']) == set(sample['ID'])
v = sub[['share_added_vessel', 'score_added_vessel']].to_numpy()
assert np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()
sub.to_csv(a.out, index=False)
print('wrote', a.out, len(sub), 'mean share', round(sub.share_added_vessel.mean(), 4))
