# P10 clean run instructions

## 1. Dataset and experiment settings

MovieLens-100K official `u1` fold: **72,000 train / 8,000 validation / 20,000 test**.
**Seed 42 only**, five factors **5, 10, 20, 40, 80**, learning-rate candidates
**0.003, 0.005, 0.01**, regularization candidates **0.02, 0.05, 0.1**, up to
**200 epochs**, **patience 30**. Tuning uses 20 factors and validation RMSE.
CPU execution uses Numba to compile the original SGD equations. SVD++ uses
per-rating exact updates with an efficient lazy implementation.

## 2. Colab (recommended)

Open `CS822_P10_Run_Colab.ipynb` in Google Colab and run it in order.
The upload cell asks for **this clean project ZIP** and creates a brand new
workspace, even if old Colab data exists. It prints model configurations,
training and validation RMSE during epochs, selected model results, and figures.
The official test is NOT run automatically.

## 3. Terminal / GitHub

From the repository root:

```bash
python -m pip install -r requirements.txt
python Scripts/download_data.py
python -m unittest discover -s tests -v
python -u -m experiments.compare_models --tune --seed 42 --split-seed 42 --output-dir results/model_comparison
python -u -m experiments.temporal_analysis --tune --seed 42 --split-seed 42
python -u -m experiments.implicit_update_ablation --seed 42
```

**Do not run `factor_sweep.py` before `compare_models --tune`**. The main
comparison already covers the five factor counts. Completed matching fits
are reused from this run's `results/checkpoints/` to avoid repetition.

## 4. Output directory

See `results/README.md` for output organization and the six folders.
No previous experiment outputs or datasets are distributed with this ZIP.

## 5. Final test evaluation, separate deliberate action

After reviewing and freezing the validation-selected factors and tuning settings,
run **in the same project directory** so the selected checkpoints are present:

```bash
python -u -m experiments.final_evaluation
```

This loads the validation-selected checkpoints and scores the official test only
once. Download the Colab results-and-checkpoints ZIP to preserve the trained
weights between sessions; the final Colab markdown explains how to restore it
explicitly later without mixing in any previous source artifacts. It refuses to run if checkpoints are missing, if data/code changed,
or if `results/final/test_results.csv` already exists. Do not choose settings
based on those test scores.
