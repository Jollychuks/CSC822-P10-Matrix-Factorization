# Matrix Factorization: MovieLens-100K

Reproduction of Koren, Bell, and Volinsky (2009) with Basic MF, Bias MF,
SVD++ and a simplified time-varying user-bias model.

## Run in Colab

Open `notebook/Matrix_Factorization_Colab_Notebook.ipynb`, run cells in order,
and upload this clean source ZIP when prompted. The ZIP filename can be anything.
The notebook uses a fresh workspace, displays progress and validation results,
and exports the newly generated results and model checkpoints.

## Settings

- Split: 72,000 training, 8,000 validation, 20,000 official held-out test.
- Seed 42, maximum 200 epochs, early-stopping patience 30.
- Fixed factor sweep: 5, 10, 20, 40, 80; learning rate 0.005,
  regularization 0.05.
- **For each model, use the lowest-validation-RMSE factor count from the fixed
  sweep** for the subsequent learning-rate/regularization grid search.
- Tuning grid: learning rates 0.003, 0.005, 0.01 and regularization
  0.02, 0.05, 0.10. Choose the lowest validation RMSE for each model.
- Final test restores the selected trained checkpoints without further fitting.

## Commands

```bash
python -m pip install -r requirements.txt
python Scripts/download_data.py
python -m experiments.factor_sweep
python -m experiments.hyperparameter_tuning
python -m experiments.temporal_analysis
python -m experiments.implicit_update_ablation
python -m experiments.final_evaluation
```

The sweep and tuning use separate result and checkpoint folders. Tuning reads
**only the best factor counts** from the sweep, not its fitted models or weights.
If running tuning as a standalone experiment, provide a factor count explicitly:

```bash
python -m experiments.hyperparameter_tuning --factors 80
```

The temporal analysis and implicit-update comparison do not require the sweep
or tuning outputs. The final held-out test depends on tuning-selected checkpoints.

Generated files are stored under `results/`. The source ZIP contains no old
ratings, trained checkpoints, figures, or result tables. Optimized CPU SGD and
best-validation-epoch restoration are retained.

**Disclosure:** AI assistance with code development and debugging should be
acknowledged in the coursework report.
