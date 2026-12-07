# submissions/

Every file is a valid Zindi submission (`ID, share_added_vessel, score_added_vessel`, 1,500 rows).
Public leaderboard = 30% of the test set; the final ranking uses the other 70%.

| File | Public LB | What it is |
|---|---:|---|
| `sub14_blend_sub11x0.6_sub12x0.4.csv` | **0.80956** | 0.6 × sub11 + 0.4 × sub12. Best so far |
| `sub11_blend_sub02x0.75_sub07x0.25.csv` | 0.80729 | 0.75 × sub02 + 0.25 × sub07 (weight worked out from those two scores) |
| `sub12_blend_cnn_gbm_minute_v9.csv` | 0.80261 | Best single model family: v9 simulator (stitched VTUAD passages, 1–3 per window), per-minute label, 0.6 CNN + 0.4 LightGBM |
| `sub16_stack_sub11_sub12.csv` | 0.80215 | 0.757 × sub11 + 0.676 × sub12 − 0.0433. Weights extrapolated from the leaderboard: **did not work**, don't repeat |
| `sub02_gbm_parametric_lowprior.csv` | 0.78652 | LightGBM, smooth parametric passages, energy label, p0 = 0.5, R ∈ [−30, 10] dB |
| `constant_0.1_starter.csv` | 0.75387 | Organisers' constant benchmark (share 0.1) |
| `kavin_notebook_ensemble.csv` | 0.72065 | Notebook solution (`notebooks/`), 7-model ensemble on its own simulator |
| `sub07_blend_cnn_gbm_vtuad_full.csv` | 0.69629 | Single VTUAD clips, energy label, high gains: overshoots (test mean 0.32) |
| `sub18_blend_cnn_gbm_union_v11.csv` | not scored yet | v11 union simulator (stitched clips + smooth passages), per-minute label, CNN + LightGBM |
| `sub17_ens_v9v10_cnn_gbm.csv` | not scored | Fixed-weight average of all v9/v10 models (3 LightGBM, 2 CNN); 0.995 correlated with sub12 |
| `sub15_blend_cnn_gbm_minute_v10.csv` | not scored | v10 simulator (up to 4 placements); 0.98 correlated with sub12 |
| `sub13_bag_smooth_gbms.csv` | not scored | Average of three smooth-passage LightGBMs (sub02 family) |
| `sub10_blend_cnn_gbm_minute.csv` | not scored | v7 simulator, per-minute label, CNN + LightGBM |
| `sub08_gbm_minute_share.csv`, `sub09_gbm_cell_share.csv` | not scored | v7 LightGBM, per-minute / per-cell label |
| `sub01`, `sub03`–`sub06` | not scored | Early experiments (first prior, parametric v2, VTUAD v5) |

## model_preds/

Raw test predictions (`.npy`, 1,500 floats in `Test.csv` row order) of every model, so blends can be tried without retraining:

| File | Model |
|---|---|
| `p50_v1_test.npy` | sub02 LightGBM (original) |
| `v1b_gbm_test.npy`, `abl_nospectral_test.npy` | smooth-passage LightGBM rebuilt from code, and without spectral features |
| `abl_energy_test.npy`, `abl_notemporal_test.npy` | ablations (energy-share features only; no temporal features) |
| `nnv1b_test.npy` | CNN on smooth passages (predicts ~0 on test, don't use) |
| `v5_gbm_test.npy`, `nnv5_test.npy`, `blend_v5_test.npy` | single VTUAD clips, energy label (sub07 = `blend_v5`) |
| `v7_min_gbm_test.npy`, `v7_cell_gbm_test.npy`, `nnv7min_test.npy` | v7 simulator |
| `v8_gbm_test.npy`, `v9e_gbm_test.npy` | VTUAD with energy label and matched prior: still overshoot (mean 0.31–0.34) |
| `v9_min_gbm_test.npy`, `v9_cell_gbm_test.npy`, `nnv9min_test.npy` | v9 simulator (sub12) |
| `v10_min_gbm_test.npy`, `nnv10min_test.npy` | v10 simulator (sub15) |
| `v11_min_gbm_test.npy`, `nnv11min_test.npy` | v11 union simulator (sub18) |

To write a blend: `python simulation_solution/src/blend_subs.py out.csv data/sample_submission.csv submissions/A.csv:0.5 submissions/B.csv:0.5`
