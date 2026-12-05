"""Weighted average of existing submission files (share column), validated and clipped.

usage: python blend_subs.py OUT.csv SAMPLE.csv FILE1.csv:W1 FILE2.csv:W2 ...
"""
import sys
import numpy as np, pandas as pd
out, sample = sys.argv[1], pd.read_csv(sys.argv[2], dtype={'ID': str})
parts = [a.rsplit(':', 1) for a in sys.argv[3:]]
w = np.array([float(x) for _, x in parts]); w /= w.sum()
p = sum(wi * pd.read_csv(f, dtype={'ID': str}).set_index('ID').loc[sample['ID'], 'share_added_vessel'].to_numpy() for (f, _), wi in zip(parts, w))
p = np.clip(p, 0, 1)
sub = pd.DataFrame({'ID': sample['ID'], 'share_added_vessel': p, 'score_added_vessel': p})
assert np.isfinite(p).all() and sub['ID'].is_unique and len(sub) == len(sample)
sub.to_csv(out, index=False); print('wrote', out, 'mean', round(float(p.mean()), 4))
