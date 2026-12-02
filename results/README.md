# Results (generated, not included)

This clean repository starts with empty subdirectories. No prior test data,
models, CSVs, or graphs are supplied. Experiment files are created during the run.

- `model_comparison/`: validation tuning, five-factor sweeps, selected models,
  training/validation learning-curve data, paper-ordering results/summary, and run configuration.
- `temporal_analysis/`: training timestamps, static vs temporal RMSE,
  matched-configuration temporal comparison, and run configuration.
- `implicit_ablation/`: per-rating vs delayed implicit-factor update experiment.
- `checkpoints/`: checkpoint metadata and weights generated in **this** workspace.
  Within this run, the cache prevents duplicate identical fits.
- `figures/`: Figure 4-style comparison, learning curves, temporal comparison,
  timestamp distribution, and SVD++ update comparison.
- `final/`: reserved for `test_results.csv` and `final_config.json` after the
  team confirms validation-based settings. Never use test RMSE for tuning.

Use **seed 42 only**. `results/final/` intentionally stays empty until the explicit
final step. All output directories contain only `.gitkeep` markers before running.
