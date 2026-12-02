# Independent experiments

All experiments load `prepare_data(seed=42, fold=1)` independently, and always
evaluate candidates on the validation set. They have unique output and checkpoint
directories. They may run in any order except for final evaluation.

| Script | Purpose | Output | Cache |
|---|---|---|---|
| `factor_sweep.py` | Team-agreed fixed LR .005, reg .05, factors 5/10/20/40/80, seed 42 | `results/model_comparison/fixed_sweep/` | `results/checkpoints/fixed_sweep/` |
| `hyperparameter_tuning.py` | LR/reg grid search at 80 factors and final selection | `results/model_comparison/tuned_selection/` | `results/checkpoints/tuned_selection/` |
| `temporal_analysis.py` | Training timestamp summary, static-vs-temporal comparison | `results/temporal_analysis/` | `results/checkpoints/temporal_analysis/` |
| `implicit_update_ablation.py` | Per-rating versus delayed SVD++ comparison | `results/implicit_ablation/` | `results/checkpoints/implicit_ablation/` |
| `final_evaluation.py` | One-time official held-out test of tuned selected checkpoints | `results/final/` | READS tuned selection ONLY |

The fixed sweep and tuning are **two different experiments**. Never label the tuned
sweep as the team's fixed-LR Figure 4 comparison. The final evaluation is the only
experiment with a deliberate dependency. All other experiments run from scratch
on the common dataset, independent of each other's results.
