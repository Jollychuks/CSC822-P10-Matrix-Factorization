# CS 822 P10 experiments

Run these commands from the repository root after downloading MovieLens-100K:

```bash
python -m pip install -r requirements.txt
python Scripts/download_data.py
python -m unittest discover -s tests -v
```

All experimental commands use the same **official MovieLens-100K fold 1** split, with 72,000 training, 8,000 validation, and 20,000 test ratings. The validation split seed is fixed at 42, independently of the model initialization seed. Unless `--final-test` is explicitly passed to `compare_models.py`, the test labels are never scored.

## Member 2: implicit-feedback model

For a short validation-only check:

```bash
python -m experiments.compare_models --variants implicit --factors 5 10 --max-epochs 5 --patience 5 --output-dir results/implicit_quick
```

For the agreed validation factor sweep (all four models):

```bash
python -m experiments.factor_sweep
```

The standard comparison uses factors **5, 10, 20, 40, 80**, learning rate **0.005**, regularization **0.05**, maximum **200 epochs**, patience **30**, and initialization seed **42**. Each model restores the checkpoint with its best validation RMSE.

Run the standard comparison and five-seed stability assessment (validation only):

```bash
python -m experiments.compare_models --stability --output-dir results/team_validation
```

The five stability seeds are **11, 21, 42, 73, 101**. All seeds use the same training and validation rows.

For a small hyperparameter search on validation before the factor sweep:

```bash
python -m experiments.compare_models --variants implicit --tune --stability --output-dir results/implicit_tuned
```

`--tune` searches learning rates `0.003 0.005 0.01` and regularization strengths `0.02 0.05 0.1` at 20 factors, then sweeps factors using the selected pair. This adds nine training runs per model, so start with `--variants implicit` and expand to other models as needed. It is not necessary to run every possible combination to use the standard fixed-setting comparison.

## Investigate the implicit SGD correction

```bash
python -m experiments.implicit_update_ablation --factors 20 --max-epochs 200 --patience 30
```

This compares `online` (correct per-rating SVD++ updates) against `delayed` (the original user-block approximation). Both runs have identical split, initialization, learning rate, regularization, rating-order policy, and stopping rules. It writes **validation RMSE only**. The original delayed implementation is retained for this ablation, not as the default method.

## Final test

Once the team freezes its model specifications and selected hyperparameters using validation only, run the combined experiment **once** with the explicit `--final-test` flag and the same fixed configuration. Do not tune factors, learning rates, regularization, or epochs based on the returned test scores.

```bash
python -m experiments.compare_models --final-test --output-dir results/final
```

The final run currently re-trains from the fixed seeds and selects the best validation epoch. Preserve the exact command and `run_config.json` in the project write-up.

## Files produced

- `validation_sweep.csv`: validation RMSE, factor count, hyperparameters, seed, best epoch, and runtime
- `selected_models.csv`: best validation configuration per model and test RMSE only on the explicit final run
- `learning_curves.csv` and `figures/learning_curves.png`: training and validation curves
- `figures/figure4_validation_comparison.png`: Figure 4-style RMSE against factor count
- `hyperparameter_tuning.csv` (when `--tune` is used)
- `seed_stability.csv` and `seed_stability_summary.csv` (when `--stability` is used)
- `run_config.json`: experimental configuration and split/seed/test policies

Any differences from the original Netflix Figure 4 should be interpreted as changes in the *ordering of methods*, not direct comparisons of RMSE values across datasets.
