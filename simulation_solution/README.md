# simulation_solution/

Simulation-trained models: real South African background windows + vessel passages mixed in linear energy,
label known by construction. `Test.csv` is used for inference only. Findings and next steps are in
[`../PROGRESS.md`](../PROGRESS.md); the full write-up is in [`../writeup/`](../writeup/).

## Run

```bash
pip install -r requirements.txt
./run_pipeline.sh                    # everything, ~2 h on 4 CPU cores; reads ../data, writes to $VESSEL_WORK (default /tmp/work)
```

Or step by step (see `run_pipeline.sh` for every command):

```bash
export VESSEL_WORK=$PWD/../work
python src/bg_pool.py                                             # background pool from ../data
cp ../data/vtuad/vtuad_strict_vessel_refs.npz $VESSEL_WORK/cache/vtuad_refs_all.npz
python src/synth.py $VESSEL_WORK/cache/syn_X_s1.npz 50000 1 --refs $VESSEL_WORK/cache/vtuad_refs_all.npz --p_param 0.2 --p_stitch 0.7 --p_multi 0.5,0.3,0.2
python src/train_gbm.py $VESSEL_WORK/cache/syn_X_s1.npz --tag mymodel --label minute --test ../data/Test.csv
python src/predict.py --test ../data/Test.csv --sample ../data/sample_submission.csv --out sub.csv --gbm mymodel:1
python src/results_table.py mymodel minute $VESSEL_WORK/cache/syn_X_s1.npz   # held-out-station RMSE per fold/station
```

## Validation

Five folds hold out whole stations (1; 5+9; 10+13; 2+6; 3+4+7). VTUAD clips are also split by hull, so
validation always uses unseen vessels. Synthetic held-out RMSE ranks ideas within one simulator; it does not
compare simulators, which is what the leaderboard is for.

## Results

| Model | Held-out RMSE (synthetic) | Public LB |
|---|---:|---:|
| Constant 0.1 | 0.255 | 0.754 |
| Received-energy baseline (floor-share features only) | 0.176 | |
| LightGBM, smooth passages, no temporal features | 0.174 | |
| LightGBM, smooth passages, no spectral features | 0.136 | |
| LightGBM, smooth passages, all features (sub02) | 0.138 | 0.787 |
| CNN + LightGBM, v9 stitched clips, per-minute label (sub12) | 0.120 (GBM) | 0.803 |
| 0.6 × sub11 + 0.4 × sub12 (sub14) | | **0.810** |

## Reproducibility

Seeds are fixed everywhere (synthetic sets by their file seed, LightGBM `seed=0`, CNN `--seed 0`).
Python 3.13 with the versions in `requirements.txt`. `predict.py` reproduces sub02 exactly from its saved models.
The original sub02 simulator code was overwritten during development; `synth.py --smooth_only` re-implements it
(test predictions correlate 0.94 with sub02, same held-out RMSE).

External data: VTUAD v1.3.2, CC BY 4.0, doi:10.5281/zenodo.23037895 (Ocean Networks Canada recordings).
