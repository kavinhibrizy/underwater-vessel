# Underwater Vessel Noise Challenge (French Embassy in South Africa, Zindi)

Estimate `share_added_vessel`, the fraction of a 15-minute × 25-band window's energy that came from an added
vessel passage. There are no training labels, so every model here is trained on **simulated mixtures**:
real South African background windows plus vessel passages mixed in linear energy, with the label known by
construction. `Test.csv` is used for inference only.

## Approach

1. **Background pool** (`src/bg_pool.py`): the released 10-station archive, 25 common deci-decade bands
   (31.6 Hz to 7.9 kHz), rows with `dur < 55 s` treated as missing, cut into 15-minute windows
   (stride 5, at least 11 valid minutes, at most 30,000 windows per recorder) → 200,104 windows.
2. **Vessel passages**
   * Recorded: VTUAD v1.3.2 strict-scenario vessel clips (ONC, 32 kHz), converted with the starter
     notebook's `minute_band_power` re-implemented in NumPy (`src/vtuad_convert.py`, matches SciPy to 1e-13),
     then `src/build_refs.py` → 487 clips from 172 hulls. Consecutive clips of one hull can be stitched.
   * Parametric (`vn.parametric_passage`): class-dependent source spectra, spreading + Thorp absorption,
     low-frequency cut, closest-point-of-approach trajectories. `--smooth_only` gives whole-window smooth passages.
3. **Mixing and labels** (`src/vn.py`, `src/synth.py`): whole-minute missingness as in the test, random channel
   response, added/background energy ratio `R ~ U(lo, hi)` dB, a fraction `p_zero` of windows left untouched.
   Four label definitions are stored (`energy`, `minute`, `cell`, `band`). The gain prior is chosen so the
   synthetic labels have E[(s − 0.1)²] close to 0.061, the value implied by the published constant benchmark
   (RMSE 0.246).
4. **Models**: LightGBM on 302 fixed per-window features (`src/train_gbm.py`, absolute levels excluded) and a
   small CNN trained on freshly generated mixtures every epoch (`src/train_nn_online.py`, `src/nnlib.py`).
5. **Validation**: five folds that hold out whole stations (1; 5+9; 10+13; 2+6; 3+4+7); VTUAD clips are
   also split by hull.

## Results so far

| Model | Held-out-station RMSE (synthetic) | Public LB (1 − RMSE) |
|---|---|---|
| Constant 0.1 | 0.255 | 0.754 |
| Received-energy baseline (floor-share features only) | 0.176 | |
| LightGBM, no temporal features | 0.174 | |
| LightGBM, no spectral features | 0.136 | |
| LightGBM, smooth passages, energy share (sub02) | 0.138 | 0.787 |
| CNN + LightGBM, VTUAD clips, energy share (sub07) | | 0.696 |

Test windows are much burstier than the released archive (median temporal SD of the 3.2 kHz band is 7.0 dB in
test vs 0.6 dB in the pool). Models trained on short recorded clips read those bursts as added energy and
overshoot; the smooth-passage model ignores them and transfers better. Details are in `writeup/main.tex`.

## Reproduce

```bash
pip install -r requirements.txt
DATA=/path/to/competition/folder VTUAD_ZIPS="/path/strict.zip.001 /path/strict.zip.002 /path/strict.zip.003" ./run_pipeline.sh
```

All random seeds are fixed (synthetic data seeds are the third argument of `synth.py`; LightGBM `seed=0`;
CNN `--seed 0`). Intermediate arrays go to `/tmp/work`. Competition data, VTUAD audio, derived arrays,
trained models and submission files are not included in this repository.

Inference only, from saved models:

```bash
python src/predict.py --test "$DATA/Test.csv" --sample "$DATA/sample_submission.csv" --out sub.csv \
    --models /tmp/work/models --gbm v1b_gbm:1
```

## Data and licences

* South African underwater acoustics: released under the challenge terms (not redistributed here).
* VTUAD v1.3.2, CC BY 4.0, doi:10.5281/zenodo.23037895 (Ocean Networks Canada recordings).
  `data/vtuad_registry.tsv` lists clip index, hull id and vessel type from the VTUAD metadata.
* Open-source tools only: NumPy, pandas, PyArrow, SciPy, LightGBM, PyTorch, Matplotlib.
