# Verified MovieLens-100K run

The CSV files and figure in this directory were produced by
`python -m experiments.compare_models` on the official u1 split, with Python
3.12.14, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. The 12 model
fits took about 313 seconds on the verification machine. The exact setup is
recorded in `run_config.json`; the validation sweep contains all factor
counts, the best checkpoint epoch and each fit's elapsed seconds.

| Selected model | Factors | Validation RMSE | Test RMSE |
|---|---:|---:|---:|
| Global mean | 0 | 1.1078 | 1.1537 |
| Plain MF | 10 | 1.1671 | 1.1486 |
| MF with biases | 20 | 0.9117 | 0.9334 |
| MF with rating-presence implicit term | 20 | 0.8989 | 0.9175 |
| MF with drifting user bias | 20 | 0.9097 | 0.9309 |

Selection used validation only; test scores are reported as measured. The
plain model's validation RMSE exceeded the global-mean baseline, even though
its test RMSE was slightly lower. The temporal user-bias extension improved
slightly over static biases on this run; it did not beat the implicit model.
These values are for MovieLens, not the paper's Netflix experiment.
