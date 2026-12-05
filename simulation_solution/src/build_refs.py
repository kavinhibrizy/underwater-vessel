"""Turn converted VTUAD clips into the reference file used by the simulator.

usage: python build_refs.py BANDS.npz REGISTRY.tsv OUT.npz
BANDS.npz    output of vtuad_convert.py (refs: per-clip (n_min, 25) linear band power, names: wav paths)
REGISTRY.tsv clip_index <tab> hull_id <tab> vessel type, from the VTUAD v1.3.2 metadata
Clips whose type is 'background' are dropped; group = hull id (used to split vessels between folds).
"""
import re, sys
import numpy as np
bands, reg_path, out = sys.argv[1:4]
D = np.load(bands, allow_pickle=True)
reg = {}
for line in open(reg_path):
    c, h, lab = line.rstrip('\n').split('\t')
    reg[int(c)] = (int(h), lab)
refs, group, clip, label = [], [], [], []
for r, n in zip(D['refs'], D['names']):
    c = int(re.search(r'/(\d+)\.wav$', str(n)).group(1))
    h, lab = reg[c]
    if lab == 'background':
        continue
    refs.append(np.asarray(r, np.float64)); group.append(h); clip.append(c); label.append(lab)
o = np.argsort(clip)
R = np.empty(len(refs), object); R[:] = [refs[i] for i in o]
np.savez(out, refs=R, group=np.array(group)[o], clip=np.array(clip)[o], label=np.array(label)[o])
print('saved', out, len(R), 'clips from', len(set(group)), 'hulls')
