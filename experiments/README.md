# Experiments

The study uses the official MovieLens-100K `u1` split and seed 42 only.

1. `python -m experiments.compare_models --tune --output-dir results/model_comparison`
   tunes hyperparameters on validation at 20 factors, then compares four
   variants over 5, 10, 20, 40, 80 factors. Saves the Figure 4-style plot,
   validation selection, learning curves, and run settings.
2. `python -m experiments.temporal_analysis --tune` describes training
   timestamps, compares bias vs temporal variants, and additionally runs a
   matched-settings temporal comparison to isolate user-bias drift.
3. `python -m experiments.implicit_update_ablation` evaluates SVD++ online
   per-rating updates against the original delayed-update approximation.
4. `python -m experiments.final_evaluation` scores frozen selected models on
   the 20,000 official test ratings **only after validation review**. It does
   not retrain or retune and refuses missing/changed checkpoints.

All scripts print per-model progress, best epoch and validation RMSE.
Intermediate fitting results are cached in `results/checkpoints/` within the
current workspace so identical configurations are not trained twice.
No prior results are included in the ZIP. All charts go to `results/figures/`.

Do not run `factor_sweep.py` before the main tuned comparison. It is an
optional fixed-hyperparameter alternative that would duplicate training.
