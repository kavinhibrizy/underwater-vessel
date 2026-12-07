#!/usr/bin/env bash
# End-to-end pipeline for the simulation-trained models.
#   DATA         competition folder (default: ../data in this repo)
#   VESSEL_WORK  where caches, models and predictions go (default: /tmp/work)
#   VTUAD_ZIPS   optional: the VTUAD v1.3.2 strict-scenario zip parts, to rebuild the clip references
#                from audio; otherwise the prebuilt data/vtuad/vtuad_strict_vessel_refs.npz is used.
# Run a single section by copying its lines; the full run takes about 2 hours on 4 CPU cores.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA=${DATA:-"$HERE/../data"}
export VESSEL_WORK=${VESSEL_WORK:-/tmp/work}
C=$VESSEL_WORK/cache; mkdir -p "$C" "$VESSEL_WORK/models" "$VESSEL_WORK/preds" "$HERE/out"
cd "$HERE"

# 1. Background pool from the released South African archive (200,104 windows, ~1 min)
python src/bg_pool.py "$DATA/South_African_Real_Acoustics/acoustics/" $C/bg_pool.npz

# 2. VTUAD vessel clips as minute x 25-band linear power (487 clips, 172 hulls)
if [ -n "${VTUAD_ZIPS:-}" ]; then
  python src/vtuad_convert.py $C/vtuad_strict_vessel_bands.npz $VTUAD_ZIPS
  python src/build_refs.py $C/vtuad_strict_vessel_bands.npz "$DATA/vtuad/vtuad_registry.tsv" $C/vtuad_refs_all.npz
else
  cp "$DATA/vtuad/vtuad_strict_vessel_refs.npz" $C/vtuad_refs_all.npz
fi
R=$C/vtuad_refs_all.npz
T="$DATA/Test.csv"; S="$DATA/sample_submission.csv"

# 3. Smooth-passage simulator, energy share, p0=0.5, R in [-30,10] dB  (sub02 / sub13 family)
for s in 101 102 103 104 105; do
  python src/synth.py $C/syn_v1b_s$s.npz 40000 $s --p_zero 0.5 --lo -30 --hi 10 --smooth_only
done
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag v1b_gbm --label energy --test "$T"
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag abl_nospectral --groups energy,temporal,misc --test "$T"
#    ablations reported in the write-up
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag abl_energy --groups energy,misc
python src/train_gbm.py $C/syn_v1b_s10{1,2,3,4,5}.npz --tag abl_notemporal --groups energy,spectral,misc

# 4. v9: stitched VTUAD passages, 1-3 per window, per-minute share  (sub12 / sub17 family)
for s in 91 92 93 94 95 96; do
  python src/synth.py $C/syn_v9_s$s.npz 50000 $s --refs $R --p_param 0.2 --p_zero 0.35 --lo -25 --hi 25 --p_stitch 0.7 --p_multi 0.5,0.3,0.2
done
python src/train_gbm.py $C/syn_v9_s9{1,2,3,4,5,6}.npz --tag v9_min_gbm --label minute --test "$T"
python src/train_gbm.py $C/syn_v9_s9{1,2,3,4,5,6}.npz --tag v9_cell_gbm --label cell --test "$T"
python src/train_nn_online.py --tag nnv9min --folds '' --full --epochs 6 --p_bgchan 0.7 --label minute --p_zero 0.35 --lo -25 --hi 25 \
  --refs $R --p_param 0.2 --p_stitch 0.7 --p_multi 0.5,0.3,0.2 --test "$T"

# 5. v10: up to 4 placements, longer stitching
for s in 111 112 113 114 115 116; do
  python src/synth.py $C/syn_v10_s$s.npz 50000 $s --refs $R --p_param 0.2 --p_zero 0.35 --lo -28 --hi 18 --p_stitch 0.8 --p_multi 0.3,0.3,0.25,0.15
done
python src/train_gbm.py $C/syn_v10_s11{1,2,3,4,5,6}.npz --tag v10_min_gbm --label minute --test "$T"
python src/train_nn_online.py --tag nnv10min --folds '' --full --epochs 6 --p_bgchan 0.7 --label minute --p_zero 0.35 --lo -28 --hi 18 \
  --refs $R --p_param 0.2 --p_stitch 0.8 --p_multi 0.3,0.3,0.25,0.15 --test "$T"

# 6. v11 union simulator: stitched clips + smooth passages (50/50), per-minute share  (sub18)
for s in 121 122 123 124 125 126; do
  python src/synth.py $C/syn_v11_s$s.npz 50000 $s --refs $R --p_param 0.5 --smooth_only --p_zero 0.45 --lo -30 --hi 8 --p_stitch 0.7 --p_multi 0.5,0.3,0.2
done
python src/train_gbm.py $C/syn_v11_s12{1,2,3,4,5,6}.npz --tag v11_min_gbm --label minute --test "$T"
python src/train_nn_online.py --tag nnv11min --folds '' --full --epochs 6 --p_bgchan 0.7 --label minute --p_zero 0.45 --lo -30 --hi 8 \
  --refs $R --p_param 0.5 --smooth_only --p_stitch 0.7 --p_multi 0.5,0.3,0.2 --test "$T"

# 7. Submissions (inference only on Test.csv)
python src/predict.py --test "$T" --sample "$S" --out out/smooth_gbm.csv --gbm v1b_gbm:1
python src/predict.py --test "$T" --sample "$S" --out out/v9_blend.csv --gbm v9_min_gbm:0.4 --nn nnv9min_full:0.6
python src/predict.py --test "$T" --sample "$S" --out out/v9v10_ensemble.csv \
  --gbm v9_min_gbm:0.1333 --gbm v10_min_gbm:0.1333 --gbm v9_cell_gbm:0.1334 --nn nnv9min_full:0.3 --nn nnv10min_full:0.3
python src/predict.py --test "$T" --sample "$S" --out out/v11_union_blend.csv --gbm v11_min_gbm:0.4 --nn nnv11min_full:0.6

# 8. Write-up figures (real-data map uses held-out-station models)
python src/analysis_real.py v9_min_gbm "$VESSEL_WORK/fig_real"
python src/make_figures.py "$T" "$VESSEL_WORK/fig_real/real_station_summary.csv" $C/syn_v9_s91.npz ../writeup/figures
