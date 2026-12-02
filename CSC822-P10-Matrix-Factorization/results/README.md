# Results produced by independent scripts

- `model_comparison/fixed_sweep/`: `validation_sweep.csv`, `selected_models.csv`,
  `paper_ordering.csv`, `reproduction_summary.json`, `run_config.json`, `learning_curves.csv`.
  Team-controlled experiment at LR .005 and reg .05.
- `model_comparison/tuned_selection/`: `hyperparameter_tuning.csv`,
  `validation_sweep.csv`, `selected_models.csv`, `run_config.json`, `learning_curves.csv`.
  Each model independently selects LR and regularization at 80 factors.
- `temporal_analysis/`: timestamps, static-vs-temporal validation comparison,
  matched experiment, learning histories.
- `implicit_ablation/`: per-rating versus delayed SVD++ validation results.
- `checkpoints/`: separate directories for each experiment, no inherited checkpoints.
- `figures/`: uniquely named graphs for each experiment.
- `final/`: `test_results.csv` and `final_config.json`, created only after tuned
  model-selection checkpoints have been saved and verified.

Outputs are generated at runtime. Only `.gitkeep` files and this README exist
in the clean project ZIP.
