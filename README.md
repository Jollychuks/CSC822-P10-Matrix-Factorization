# CSC 822 P10: Matrix Factorization for Recommender Systems

Reproduction of Koren, Bell, and Volinsky (2009), *Matrix Factorization
Techniques for Recommender Systems*, using **MovieLens-100K**.

This is a **fresh independent source package**. It contains no dataset,
training output, cached weights, prior CSVs, or figures. `results/` includes
empty output directories only. The downloader obtains the official dataset
when executed.

## Models

- Global training-mean baseline
- Basic MF, regularized SGD on observed ratings (Eq. 1)
- Bias MF with user/item offsets (Eqs. 4 and 5)
- Implicit-feedback MF / SVD++ (Eq. 6, training-only histories, exact per-rating updates)
- Temporal MF with a time-varying user bias (scoped Eq. 7 extension)

## Agreed protocol

MovieLens-100K, official fold 1. Split 72,000/8,000/20,000.
Seed 42 only. Factors 5, 10, 20, 40, 80. Maximum 200 epochs; early-stopping
patience 30. Standard LR 0.005, regularization 0.05; validation tuning uses
LR 0.003/0.005/0.01 and regularization 0.02/0.05/0.1 at 20 factors.
Use the best validation checkpoint for each model. The official test ratings
stay held out until the final decision.

## Run (Google Colab)

Upload `CS822_P10_Run_Colab.ipynb` to Colab, then upload the project ZIP when
prompted in the first code cell. This runs a fresh workspace with visible
progress, tables, and plots. Do not manually run the duplicate fixed-factor
sweep first. Download new outputs and trained checkpoints at the end. The output ZIP can be
restored explicitly later to perform final testing after team review.

## Run (terminal / VS Code / GitHub)

```bash
python -m pip install -r requirements.txt
python Scripts/download_data.py
python -m unittest discover -s tests -v
python -u -m experiments.compare_models --tune --output-dir results/model_comparison
python -u -m experiments.temporal_analysis --tune
python -u -m experiments.implicit_update_ablation
```

Final official test scoring is a **separate, deliberate step**:

```bash
python -u -m experiments.final_evaluation
```

Read `FRESH_RUN_GUIDE.md` for the full reproducibility instructions and
`results/README.md` for every output folder. The model classes are in `src/`,
the shared experiments are in `experiments/`, and unit tests are in `tests/`.
The provided notebook shows live training progress. No GPU is required.

**Disclosure:** The team should describe the use of AI for code assistance,
debugging, and editing in its two-page IEEE report, as required by the course.
