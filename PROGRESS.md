# Progress and handoff notes

Last updated 7 Dec 2026. Best public score **0.80956** (sub14). Benchmark (constant 0.1) is 0.75387.

**Deadline: 13 Dec 2026, 11:30 UTC (18:30 WIB)** for predictions, final selection of 2 submissions, and the write-up.
Limit: 2 submissions per day. Public leaderboard = 30% of test, final ranking = the other 70%.

## 1. Leaderboard history

| Date | Submission | Public | Idea |
|---|---|---:|---|
| 5 Dec | `kavin_notebook_ensemble` | 0.72065 | notebook: 7-model ensemble, own simulator (88% positive, mean share 0.46) |
| 5 Dec | sub07 | 0.69629 | CNN + LightGBM on single VTUAD clips, energy label, gains up to +20 dB |
| 5 Dec | sub02 | 0.78652 | LightGBM on smooth parametric passages, energy label, p0 = 0.5, R ∈ [−30, 10] dB |
| 6 Dec | sub11 | 0.80729 | 0.75 × sub02 + 0.25 × sub07 |
| 6 Dec | sub12 | 0.80261 | v9 simulator: stitched VTUAD passages, 1–3 per window, per-minute label, CNN + LightGBM |
| 6 Dec | sub16 | 0.80215 | sub11 + sub12 with weights extrapolated from the leaderboard (failed: predicted 0.817) |
| 7 Dec | sub14 | **0.80956** | 0.6 × sub11 + 0.4 × sub12 |
| 7 Dec | sub18 | pending | v11 union simulator (stitched clips + smooth passages in one training set) |

All files and raw model predictions are in `submissions/` (see `submissions/README.md`).

## 2. What we learned

1. **Match the label spread to the benchmark.** The constant-0.1 benchmark scores RMSE 0.246, so the hidden
   labels satisfy E[(s − 0.1)²] ≈ 0.061. A simulator whose labels are much more spread out overshoots on test:
   the notebook's simulator (mean share 0.46, 88% positives) is far above that and scores below the benchmark.
   Every model here uses a gain range chosen so its synthetic labels give ≈ 0.06–0.066. A matched prior is
   necessary but not enough: sub07 had one (0.064) and still overshot, see point 2.
   This uses only the published benchmark number, never test labels.
2. **Test windows are much burstier than the released archive** (`writeup/figures/burstiness.pdf`):
   the median temporal SD of the 3.2 kHz band is 7.0 dB in test vs 0.6 dB in the archive; 77% of test windows
   have 1–4 short runs of loud minutes. This decides which simulator transfers:
   * single short clips + window-energy label → every burst looks like a huge added share → overshoot (sub07);
   * smooth whole-window passages → model ignores bursts → decent (sub02);
   * stitched clips placed 1–3 times + **per-minute** label (mean over minutes of the added share per minute)
     → responds to bursts without overshooting → best single family (sub12).
3. **The two families are complementary** (test-prediction correlation 0.39). Plain averages of sub02-type and
   sub12-type models beat both (sub11, sub14).
4. **Don't extrapolate blend weights from the leaderboard.** Interpolating between two scored submissions
   worked; pushing weights beyond 1 (sub16) lost 0.015 against the estimate. Use fixed, simple averages.
5. Held-out-station ablations (smooth simulator, synthetic RMSE): all features 0.138, no spectral 0.136,
   no temporal 0.174, energy-share features only 0.176, constant 0.255. The minute-to-minute dynamics carry the signal.
6. A CNN trained on smooth passages predicts ~0 on test (out of distribution); keep that family LightGBM-only.
7. Energy label with VTUAD clips overshoots even with a matched prior (v8, v9e: test mean 0.31–0.34), so the
   organisers' label behaves more like the per-minute share for burst-like additions.

## 3. Rules to respect (disqualification risk)

* `Test.csv` is **inference only**: no fitting, calibrating, pseudo-labelling or building training examples from
  test inputs. This rules out adversarial validation that trains on test features, DANN/CORAL domain adaptation
  with test windows, test-time training and pseudo-labels. Fixed per-window transforms and looking at summary
  statistics are fine.
* No leaderboard probing to reconstruct labels. Choosing between a few submissions is fine.
* Open-source tools only, no AutoML. Declare external data (VTUAD v1.3.2, CC BY 4.0).
* Top 10 must hand over reproducible code within 48 hours: keep seeds fixed and commands in `run_pipeline.sh`.
* Keep the repo private until the close.

## 4. How the main pipeline works (`simulation_solution/`)

| Script | Role |
|---|---|
| `src/bg_pool.py` | Parquet archive → 200,104 background windows (15 × 25 dB) |
| `src/vtuad_convert.py`, `src/build_refs.py` | VTUAD audio → minute × band references (prebuilt copy in `data/vtuad/`) |
| `src/vn.py` | Simulator (parametric passages, clip placement and stitching, mixing, missing minutes, 4 label definitions) and the 302 LightGBM features |
| `src/synth.py` | Writes a synthetic training set; every simulator knob is a flag |
| `src/train_gbm.py` | LightGBM with 5 station-held-out folds (VTUAD hulls also split), saves OOF and test predictions |
| `src/train_nn_online.py`, `src/nnlib.py` | CNN trained on fresh mixtures every epoch |
| `src/predict.py` | Inference from saved models, blends GBM and CNN |
| `src/blend_subs.py` | Weighted average of submission files |
| `src/analysis_real.py`, `src/make_figures.py` | Real-data station map and write-up figures |

Key simulator flags: `--p_zero` (share of untouched windows), `--lo/--hi` (added/background energy ratio range, dB),
`--refs` + `--p_param` (VTUAD clips vs parametric passages), `--p_stitch` (join consecutive clips of one hull),
`--p_multi` (probabilities of 1, 2, 3, … placements per window), `--smooth_only` (smooth whole-window parametric
passages). Labels for all four definitions are stored; pick one with `--label energy|minute|cell|band`.

Folders: data is read from `data/` automatically; caches, models and predictions go to `$VESSEL_WORK`
(default `/tmp/work`).

## 5. Next steps (in order of expected value)

1. **Score sub18** (union simulator). If it beats sub12, average it with the sub02 family
   (e.g. 0.5 × sub18 + 0.5 × sub13) as a fixed-weight candidate.
2. **Train the notebook's best architecture (SpecBiGRU, OOF 0.137 on its own data) on our v9/v11 simulator data.**
   Its sequence model may beat our CNN; the simulator, not the model, was what held the notebook at 0.72.
   Generate data with `synth.py` (`yall[:, 1]` is the per-minute label) and train on station-held-out folds.
3. **Extra fixed per-window features** from the notebook plan: NMF with background/vessel dictionaries learnt from
   the archive and VTUAD (not from test), minimum-statistics noise floor. Add them to `vn.features` and retrain v9 GBM.
4. **Simulator variants**, each with the prior re-matched to E[(s − 0.1)²] ≈ 0.06: per-cell instead of per-minute
   label; clip count distribution; share of smooth passages in the union simulator.
5. **Bagging**: same simulator, different seeds; average.

Each new idea should first be checked on held-out stations (`results_table.py`), then submitted alone once,
then averaged with fixed weights.

## 6. Final selection plan (13 Dec)

Pick two that fail differently:
* the best fixed-weight cross-family average (currently sub14), and
* the best principled single-simulator ensemble with no leaderboard-derived weight (currently sub12/sub17, or sub18 if it scores higher).

## 7. Write-up status (`writeup/`)

`writeup_draft.pdf` builds from `main.tex` with pdflatex (5 pages; limit 4–6, PDF ≤ 10 MB, code ≤ 10 MB).
Done: method, held-out evaluation, ablations, leaderboard table, burstiness analysis, real-data examples, station
map with day-block bootstrap intervals, interpretability, limitations, reproducibility.
To do: final scores and final selection, any new model, last proofread.
