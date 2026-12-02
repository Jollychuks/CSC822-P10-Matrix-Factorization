# Results

Results are generated during execution.

- `model_comparison/fixed_sweep/`: fixed-parameter validation comparison.
- `model_comparison/tuned_selection/`: LR/regularization tuning at the
  selected factor count for each model, selected checkpoints and histories.
- `temporal_analysis/`: temporal user-bias comparison and timestamp analysis.
- `implicit_ablation/`: SVD++ online/delayed update comparison.
- `checkpoints/`: independent model checkpoints by experiment.
- `figures/`: experiment plots.
- `final/`: held-out test RMSE after checkpoint-based evaluation.
