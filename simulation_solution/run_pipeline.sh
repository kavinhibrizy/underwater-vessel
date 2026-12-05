#!/usr/bin/env bash
# End-to-end pipeline. Set DATA to the competition folder (Test.csv, sample_submission.csv,
# South_African_Real_Acoustics/) and VTUAD_ZIPS to the VTUAD v1.3.2 strict-scenario zip parts.
# Intermediate files go to /tmp/work (cache/, models/, preds/), as hard-coded in the scripts.
set -euo pipefail
DATA=${DATA:?set DATA to the competition folder}
C=/tmp/work/cache; mkdir -p $C /tmp/work/models /tmp/work/preds submissions
cd "$(dirname "$0")"

# 1. Background pool from the released South African archive (200,104 windows)
python src/bg_pool.py "$DATA/South_African_Real_Acoustics/acoustics/" $C/bg_pool.npz

# 2. VTUAD clips -> minute x 25-band linear power, then reference file (487 vessel clips, 172 hulls)
if [ -n "${VTUAD_ZIPS:-}" ]; then
  python src/vtuad_convert.py $C/vtuad_strict_vessel_bands.npz $VTUAD_ZIPS
  python src/build_refs.py $C/vtuad_strict_vessel_bands.npz data/vtuad_registry.tsv $C/vtuad_refs_all.npz
fi

# 3. Smooth-passage simulator, energy share, p0=0.5, R in [-30,10] dB (sub02 family)
for s in 101 102 103 104 105; do
  python src/synth.py $C/syn_v1b_s$s.npz 40000 $s --p_zero 0.5 --lo -30 --hi 10 --smooth_only
done
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag v1b_gbm --label energy --test "$DATA/Test.csv"
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag abl_nospectral --groups energy,temporal,misc --test "$DATA/Test.csv"

# Ablations reported in the write-up
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag abl_energy --groups energy,misc
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag abl_notemporal --groups energy,spectral,misc

# 4. Recorded VTUAD clips + 20% parametric, labels for every share definition (v7), per-minute share
for s in 71 72 73 74 75 76; do
  python src/synth.py $C/syn_v7_s$s.npz 50000 $s --refs $C/vtuad_refs_all.npz --p_param 0.2 --p_zero 0.4 --lo -30 --hi 20
done
python src/train_gbm.py $C/syn_v7_s7{1,2,3,4,5,6}.npz --tag v7_min_gbm --label minute --test "$DATA/Test.csv"

# 5. v9: stitched multi-clip passages, 1-3 placements per window, per-minute share
for s in 91 92 93 94 95 96; do
  python src/synth.py $C/syn_v9_s$s.npz 50000 $s --refs $C/vtuad_refs_all.npz --p_param 0.2 --p_zero 0.35 --lo -25 --hi 25 --p_stitch 0.7 --p_multi 0.5,0.3,0.2
done
python src/train_gbm.py $C/syn_v9_s9{1,2,3,4,5,6}.npz --tag v9_min_gbm --label minute --test "$DATA/Test.csv"
python src/train_nn_online.py --tag nnv9min --folds '' --full --epochs 6 --p_bgchan 0.7 --label minute --p_zero 0.35 --lo -25 --hi 25 \
  --refs $C/vtuad_refs_all.npz --p_param 0.2 --p_stitch 0.7 --p_multi 0.5,0.3,0.2 --test "$DATA/Test.csv"

# 6. Submissions (inference only on Test.csv)
python src/predict.py --test "$DATA/Test.csv" --sample "$DATA/sample_submission.csv" --out submissions/smooth_gbm.csv --gbm v1b_gbm:1
python src/predict.py --test "$DATA/Test.csv" --sample "$DATA/sample_submission.csv" --out submissions/v9_minute_blend.csv \
  --gbm v9_min_gbm:0.4 --nn nnv9min_full:0.6
