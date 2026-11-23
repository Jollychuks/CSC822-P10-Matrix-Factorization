# CSC 822 P10: Matrix Factorization for Recommender Systems

Runnable project for a small-data reproduction of Koren, Bell and Volinsky, *Matrix Factorization Techniques for Recommender Systems*, IEEE Computer 42(8), 30–37 (2009).

## Run from a fresh GitHub checkout

Python 3.10+ and internet access for the first dataset download are required. From the directory containing this README:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

`run.py` downloads MovieLens-100K from GroupLens, checks the archive, runs the four models, and writes `results/validation_sweep.csv`, `results/selected_models.csv`, `results/run_config.json`, and `results/figures/factor_sweep.png`. No GPU or API keys are needed. The sweep takes minutes on a CPU, depending on processor speed and when early stopping occurs. The implicit variant is slowest. The first run needs access to `files.grouplens.org`. If blocked, manually obtain `ml-100k.zip` from [GroupLens](https://grouplens.org/datasets/movielens/100k/), place it at `data/ml-100k.zip`, and rerun. Ratings are not included in this project ZIP.

For a quick smoke run that is not the reported experiment:

```bash
python run.py --factors 5 --max-epochs 2
```

To rerun without downloading: `python -m experiments.compare_models`.

Defaults use seed 42, learning rate 0.005, regularization 0.05, maximum 50 epochs, patience 7, and latent factors 5, 10 and 20. The document's 20-factor setting is included. Change the grid with `python run.py --factors 5 10 20 40`. Add `--no-test` for validation-only exploration.

## Methods and evaluation

- `src/mf_basic.py`: Equation 1's plain dot product, with Equation 2's observed-only regularized SGD.
- `src/mf_bias.py`: Equations 4 and 5, global/user/item biases plus latent factors.
- `src/mf_implicit.py`: Equation 6's rating-presence implicit history term, without demographic attributes.
- `src/mf_temporal.py`: Equation 7's time-varying user bias only, with static item biases and factors. This is a scoped extension, not the paper's full temporal model.

Shared update rules are in `src/models.py`. All variants use the official `u1.base` (80,000 ratings) and `u1.test` (20,000) split. The loader reserves 8,000 ratings from base for validation, leaving 72,000 for training, while keeping users and movies represented in training. Models share the split, train-only mean, seed, clipping rule, factor-count grid, learning rate, regularization, maximum epochs and patience. Implicit histories and temporal reference dates use only the training ratings. Each model's factor count and epoch are selected by validation RMSE. The saved checkpoint is scored on the official test set once. `selected_models.csv` includes a global-mean baseline. For further exploration, use `--no-test`, then run one final test after choices are fixed.

Figure 4 of the paper uses a much larger Netflix dataset and different parameter counts. Its numeric RMSE values cannot be copied to MovieLens-100K. Compare ordering and trends and report any contrary findings. Rating presence is a weaker implicit signal than an independent browsing or purchase history. The original Netflix dataset is not redistributed or used here.

## Other commands

```bash
python -m scripts.download_data
python -m src.data_loader
python -m src.baseline
python -m experiments.factor_sweep --factors 5 10 20
python -m experiments.temporal_analysis --factors 5 10 20
python -m unittest discover -s tests -v
```

`factor_sweep.py` is validation-only. `temporal_analysis.py` compares the static and drifting user-bias models. Scripts write to the same `results/` files, so copy outputs before subsequent runs if you want to keep them. `report/` and `presentation/` contain guidance, not invented results. Fill in measured findings, explain deviations, and disclose how AI assistance was used before submission.

Paper: https://www.cs.columbia.edu/~blei/fogm/2018F/materials/KorenBellVolinsky2009.pdf

Dataset: https://grouplens.org/datasets/movielens/100k/

## Verified example run

Using the defaults above on the official u1 split, the full comparison took
approximately 313 seconds for model fitting on the verification machine
(Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8). The
validation-selected 20-factor implicit model obtained test RMSE 0.9175.
The time-varying user-bias model obtained 0.9309, compared with 0.9334 for
static biases. See `results/README.md` and the CSVs for all measured values.
