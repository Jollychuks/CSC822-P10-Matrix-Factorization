# CS 822 P10: Matrix Factorization Reproduction

A clean, standalone MovieLens-100K implementation of Koren et al. (2009).
Every experiment is a separate command with its **own output and checkpoint folders**.
No experiment needs another experiment's result files. **Only final held-out
test evaluation needs the frozen model-selection checkpoints**, by design.

**Repository folders:** See `DIRECTORY_STRUCTURE.md` for the exact team-aligned folder tree and independent results subdirectories.

## Agreed protocol

- Official MovieLens-100K fold 1, with `u1.base` split deterministically into
  72,000 training + 8,000 validation ratings (seed 42), while `u1.test` contains
  20,000 untouched final ratings.
- Basic MF, Bias MF, SVD++ (per-rating implicit updates), and temporal user-bias MF.
- **Fixed sweep**: factors 5, 10, 20, 40, 80; learning rate **0.005**;
  regularization **0.05**; initialization seed **42**.
- All runs: up to 200 epochs, early-stopping patience 30, restore best validation epoch.
- **Separate tuning** at 80 factors: LR 0.003, 0.005, 0.01 and regularization
  0.02, 0.05, 0.10. Select the lowest validation RMSE for each model.
- No five-seed experiment; user specifically requested seed 42 only.
- Official test set is evaluated once after validation-only model selection.

## Google Colab notebook

Open `notebook/Matrix_Factorization_Colab_Notebook.ipynb` in Google Colab.
It reads `notebook/RUN_PROTOCOL.json` for setup verification and runs each experiment
from the repository root. Neither file contains previous experiment outputs.

## Run each experiment independently

```bash
python -m pip install -r requirements.txt
python Scripts/download_data.py
python -m unittest discover -s tests -v

# Fixed team-comparable Figure 4 factor sweep (20 fits)
python -u -m experiments.factor_sweep

# Standalone tuning and selected model checkpoints (36 candidate fits)
python -u -m experiments.hyperparameter_tuning

# Standalone temporal time-drift analysis
python -u -m experiments.temporal_analysis

# Standalone SVD++ online-versus-delayed update comparison
python -u -m experiments.implicit_update_ablation

# Only after tuned validation selection is complete:
python -u -m experiments.final_evaluation
```

You may run the first four experiments **in any order**, including separately in
different Colab sessions or teammate branches, provided each has the shared dataset
and this same code. They do not load another experiment's outputs. The final test
deliberately reads `results/model_comparison/tuned_selection` and
`results/checkpoints/tuned_selection` but never trains another model.

Running this source project does not import any previous experiment files.
A new Colab workspace is created per extraction. Within a **single experiment**,
checkpoints allow restarting an identical interrupted run; they are never shared
across the four experiments. The clean downloadable ZIP has **no results or models**.

## Outputs

See `results/README.md` and `experiments/README.md` for every folder and generated file.
When merging branches, review conflicts in the shared `src/` interfaces and
`experiments/` scripts. Do not merge generated `data/ml-100k`, `results/` CSVs,
figures, compiled caches or checkpoint files into the repository.

## Implementation notes

Optimized Numba CPU SGD, numerical-equivalence unit tests, and progress messages
are retained. SVD++ histories contain training-only interactions. Temporal model
is a simplified user-bias drift extension, not full TimeSVD++.

**AI use:** Disclose code assistance, debugging, and editing in the course report.
