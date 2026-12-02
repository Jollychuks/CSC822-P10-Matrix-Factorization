# Independent experiments and GitHub branch integration

## What runs on its own

Each of the four experiment scripts needs only the checked-in source code,
requirements, and the shared MovieLens-100K dataset downloaded by
`python Scripts/download_data.py`.

| Experiment | Standalone command | Independent output |
|---|---|---|
| Fixed Figure 4 comparison | `python -m experiments.factor_sweep` | `results/model_comparison/fixed_sweep/` |
| Validation tuning | `python -m experiments.hyperparameter_tuning` | `results/model_comparison/tuned_selection/` |
| Temporal drift extension | `python -m experiments.temporal_analysis` | `results/temporal_analysis/` |
| SVD++ update ablation | `python -m experiments.implicit_update_ablation` | `results/implicit_ablation/` |

Each experiment has its own checkpoint folder in `results/checkpoints/`.
Running one does not require the output of another. Its cache is created
fresh within its own execution. Do not upload old results to a new run.

## One intentional dependency

`python -m experiments.final_evaluation` reads the tuning selection and
its checkpoint files to evaluate exactly the frozen models on official
`u1.test`. It never retrains. This is the sole experiment dependency.

## Merging branches

1. Commit the implementation files, tests and documentation, **not** generated
   datasets, model checkpoints, figures, logs, or experiment result tables.
2. Because multiple members edit `src/` and `experiments/`, reconcile merge
   conflicts deliberately. The Python class interfaces differ between some
   teammate branches. Do not blindly overwrite Basic MF, Bias MF, SVD++, or
   Temporal MF modules with files from another branch.
3. Retain one shared dataset loader, RMSE implementation, and model API in the
   integrated repository. Run the unit tests and independent experiment scripts
   again after integration to detect interface or semantic changes.
4. Report the fixed-LR Figure 4 comparison separately from the model-tuning
   experiment. Do not pool their RMSE scores without identifying settings.
5. Seed 42 is intentionally the only model initialization seed in this package.

This package is independently runnable before any GitHub merge. A conflict-free
Git merge cannot be guaranteed until the other branches have been reconciled.
