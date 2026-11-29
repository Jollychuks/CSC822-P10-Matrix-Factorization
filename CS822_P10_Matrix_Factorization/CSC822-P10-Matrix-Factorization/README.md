# CSC 822: P10 Matrix Factorization (MovieLens-100K)

Reproduction of Koren, Bell, and Volinsky (2009), *Matrix Factorization Techniques for Recommender Systems*.
Four models: basic MF, bias-aware MF, implicit-feedback MF (SVD++-style Eq. 6), and temporal user-bias MF (scoped Eq. 7 extension).

## Project structure

```text
CSC822-P10-Matrix-Factorization/
├── Scripts/           # download_data.py
├── data/              # README, auto-downloaded MovieLens-100K
├── src/               # data loader, metrics, baseline, four MF models
├── experiments/       # factor sweep, comparison, temporal, ablation
├── tests/             # executable unit tests
├── results/           # figures and CSV/JSON outputs (created by runs)
├── report/            # team report location
├── presentation/      # team slides location
├── requirements.txt
└── README.md
```

The folders are **already included** in this ZIP. New result files are produced by the scripts.
The MovieLens data is not included: download it using the command below.
Empty folders contain `.gitkeep` because GitHub does not track empty directories.

## Setup

Open a terminal in the repository root and run:

```bash
python -m pip install -r requirements.txt
python Scripts/download_data.py
python -m unittest discover -s tests -v
```

The official MovieLens-100K `u1.base`/`u1.test` files give an 80,000/20,000
base/test split. The shared loader with split seed **42** reserves 8,000 base ratings
for validation, leaving **72,000 train / 8,000 validation / 20,000 test**.
The validation set is used for tuning. The test set is reserved until the protocol is finalized.

## Quick verification: Member 2

```bash
python -m experiments.compare_models --variants implicit --factors 5 10 --max-epochs 5 --patience 5 --output-dir results/implicit_quick
```

## Full agreed validation experiments

```bash
python -m experiments.factor_sweep
python -m experiments.compare_models --stability --output-dir results/team_validation
```

Defaults: latent factors **5, 10, 20, 40, 80**; learning rate **0.005**; L2
regularization **0.05**; maximum **200 epochs**; patience **30**; seed **42**;
five-seed stability check **11, 21, 42, 73, 101**.
Best weights are restored from the minimum validation-RMSE epoch.

For optional validation-based hyperparameter tuning:

```bash
python -m experiments.compare_models --variants implicit --tune --stability --output-dir results/implicit_tuned
```

For Member 2's original versus corrected SVD++ update comparison:

```bash
python -m experiments.implicit_update_ablation
```

**Final test:** only after the team selects all hyperparameters on validation data,
run the same preselected configuration with `--final-test` and `--output-dir results/final`.
Do not use test results to choose configurations.

Additional details, command arguments, output files, and runtime notes are in
[`experiments/README.md`](experiments/README.md) and [`MEMBER2_UPDATE_NOTES.md`](MEMBER2_UPDATE_NOTES.md).

## Attribution and scope

Member 1: basic MF, biased MF, and shared data setup.
Member 2: SVD++ implicit-feedback MF and model-comparison support.
Member 3: scoped temporal user-bias model.

This package preserves the other members' model source code from the uploaded original project ZIP.
Existing outputs have been moved to `results/archived_pre_update/` to avoid confusing
them with results produced after the Member 2 SGD fix.

The full original Netflix dataset is no longer available for redistribution;
MovieLens-100K serves as a smaller public reproduction dataset, so our target
is the *ordering and trends* of Figure 4, not its numerical Netflix RMSE.

AI-assisted implementation and debugging should be disclosed as required by the course.
