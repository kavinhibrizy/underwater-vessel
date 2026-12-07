# Underwater Vessel Noise Challenge (Zindi, French Embassy in South Africa)

Predict `share_added_vessel`: the fraction of a 15-minute × 25-band window's energy that came from an added
vessel passage. Score = 1 − RMSE. No training labels exist, so every model is trained on simulated mixtures
(real South African backgrounds + vessel passages, label known by construction).

**Best public score: 0.80956 (`submissions/sub14_...csv`).** Deadline for predictions and write-up:
**13 Dec 2026, 11:30 UTC (18:30 WIB)**. Start with [`PROGRESS.md`](PROGRESS.md): what we tried, what works,
and what to do next.

## Repository layout

```
PROGRESS.md              handoff notes: leaderboard history, findings, next steps, rules
data/                    competition files + VTUAD clip references (see data/README.md)
simulation_solution/     main pipeline: simulator, LightGBM, CNN, inference (Python scripts)
notebooks/               notebook solution (underwater_vessel_solution.ipynb) and its notes (ML_RESULTS.md)
submissions/             every submission file with its public score, plus raw model predictions
writeup/                 LaTeX write-up (main.tex), figures, current PDF draft
```

## Quick start

```bash
git clone https://github.com/kavinhibrizy/underwater-vessel.git && cd underwater-vessel
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r simulation_solution/requirements.txt

# Rebuild the background pool, then train the best single family (v9) and write a submission
export VESSEL_WORK=$PWD/work                              # caches, models, predictions (gitignored)
cd simulation_solution
python src/bg_pool.py                                     # reads ../data automatically
mkdir -p $VESSEL_WORK/cache && cp ../data/vtuad/vtuad_strict_vessel_refs.npz $VESSEL_WORK/cache/vtuad_refs_all.npz
for s in 91 92 93 94 95 96; do
  python src/synth.py $VESSEL_WORK/cache/syn_v9_s$s.npz 50000 $s --refs $VESSEL_WORK/cache/vtuad_refs_all.npz \
    --p_param 0.2 --p_zero 0.35 --lo -25 --hi 25 --p_stitch 0.7 --p_multi 0.5,0.3,0.2
done
python src/train_gbm.py $VESSEL_WORK/cache/syn_v9_s9{1,2,3,4,5,6}.npz --tag v9_min_gbm --label minute --test ../data/Test.csv
python src/predict.py --test ../data/Test.csv --sample ../data/sample_submission.csv --out my_sub.csv --gbm v9_min_gbm:1
```

`simulation_solution/run_pipeline.sh` runs every model end to end (about 2 hours on 4 CPU cores).
The notebook in `notebooks/` runs as before; it now reads its inputs from `data/`.

Keep this repository **private** until the competition closes: Zindi does not allow sharing code or data outside the team.
