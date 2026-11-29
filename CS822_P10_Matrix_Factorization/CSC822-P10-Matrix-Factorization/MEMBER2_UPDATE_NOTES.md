# Member 2 review-update notes

This patch is for the **existing `Jolly` branch** of `akanjidan/CSC822-P10-Matrix-Factorization`. It does not contain replacements for another member's model implementation or the shared dataset loader.

## Changed files

| Path | Change |
| --- | --- |
| `src/mf_implicit.py` | Default SVD++ implicit-feedback SGD now updates each `x_j` after every training rating, with the per-rating L2 penalty. Its cached user representation is also updated after every rating. `update_mode="delayed"` preserves the previous approximation for a controlled comparison only. |
| `experiments/compare_models.py` | Consistent 5/10/20/40/80 factor sweep, 200 max epochs, patience 30, fixed seed 42 and split seed 42, validation-only hyperparameter tuning, five-seed RMSE summary, learning-curve and checkpoint metadata, and explicit opt-in final testing. |
| `experiments/factor_sweep.py` | Uses the same settings as the comparison script and never scores the official test set. |
| `experiments/implicit_update_ablation.py` | New: controlled online-SGD vs delayed-update validation comparison. |
| `experiments/README.md` | Commands and experiment protocol. |
| `tests/test_mf_implicit.py` | New: tests for training-only implicit histories, per-rating updates, regularization schedule, cache equivalence, and reproducibility. |

## Apply the patch

1. Switch to your own working branch based on `Jolly` (or the agreed team integration branch).
2. Copy these files into the matching folders at the **existing repo root**, replacing only the same named files.
3. Run `python -m unittest discover -s tests -v`.
4. Download data using `python Scripts/download_data.py` if needed.
5. Run `python -m experiments.compare_models --variants implicit --factors 5 10 --max-epochs 5 --patience 5 --output-dir results/implicit_quick`.
6. Review and commit; open or update your pull request. The team can run the full factor sweep and five-seed analysis after review.

## Verification performed before packaging

- Seven Member 2 unit tests passed.
- Validation-only implicit `online` and `delayed` runs completed against the actual official MovieLens-100K first-fold ratings, using 2 epochs for a smoke check. These **are not final scores**.
- Validation-only sweep completed for basic, bias, implicit, and temporal model classes at 5 factors, using 2 epochs for an integration check.
- Validation-only hyperparameter tuning, model selection, seed stability, and figure creation ran with a reduced one-epoch setting. The **full 200-epoch, five-factor experimental grid has not been executed** in this packaging check.

## Scientific interpretation

Equation 6 uses the set of items rated by each user in the **training set**. The rating-presence information is available during fitting, but validation and test interactions are never added to `N(u)`. This matters because otherwise an evaluation sample would alter its own prediction through the user's history.

For `online` SVD++, each rating error contributes a gradient to **every** implicit history vector `x_j` belonging to its user, and applies L2 shrinkage on the same step. The previous `delayed` mode accumulated rating errors while keeping implicit vectors fixed, and applied shrinkage only once after the user's entire block. That produces a different optimization trajectory, which is why we retain the controlled ablation.

The professor permits AI-assisted scaffolding/debugging with disclosure. Record that assistance at the end of the two-page report, as instructed.
