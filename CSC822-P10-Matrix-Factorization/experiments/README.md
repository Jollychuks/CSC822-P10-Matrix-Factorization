# Experiments

| Script | Purpose | Results |
|---|---|---|
| `factor_sweep.py` | Fixed LR 0.005, regularization 0.05; factors 5, 10, 20, 40, 80 | `results/model_comparison/fixed_sweep/` |
| `hyperparameter_tuning.py` | Choose each model's best factor from fixed sweep; grid-search LR and regularization with fresh training | `results/model_comparison/tuned_selection/` |
| `temporal_analysis.py` | Compare temporal user bias against static bias | `results/temporal_analysis/` |
| `implicit_update_ablation.py` | Compare online and delayed SVD++ updates | `results/implicit_ablation/` |
| `final_evaluation.py` | Score selected checkpoints on held-out test, without retraining | `results/final/` |

All training scripts have separate checkpoint directories. Tuning reads fixed
sweep **factor choices only**. For a standalone tuning run without a completed
sweep, pass `--factors N` explicitly.
