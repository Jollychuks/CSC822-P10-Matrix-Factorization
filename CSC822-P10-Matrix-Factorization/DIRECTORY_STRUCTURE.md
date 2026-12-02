# Team Repository Directory Structure

This source package follows the directory layout defined under **C. Code Structure** in the team's project document. The original GitHub repository additionally contains the `Scripts/` downloader, so it remains in place rather than creating a merge conflict.

```text
CSC822-P10-Matrix-Factorization/
├── Scripts/                         # Existing shared-repository downloader
│   └── download_data.py
├── data/                            # Common MovieLens data and dataset instructions
│   └── README.md
├── src/                             # Shared models and metrics
│   ├── data_loader.py
│   ├── metrics.py
│   ├── baseline.py
│   ├── mf_basic.py
│   ├── mf_bias.py
│   ├── mf_implicit.py
│   ├── mf_temporal.py
│   └── fast_kernels.py             # Numerical optimization helper
├── experiments/                     # Independently runnable experiment scripts
│   ├── compare_models.py
│   ├── factor_sweep.py             # Fixed LR 0.005, reg 0.05, seed 42
│   ├── hyperparameter_tuning.py    # Separate validation tuning at 80 factors
│   ├── temporal_analysis.py
│   ├── implicit_update_ablation.py
│   └── final_evaluation.py
├── tests/
├── notebook/                       # Colab runner and run protocol
│   ├── Matrix_Factorization_Colab_Notebook.ipynb
│   └── RUN_PROTOCOL.json
├── results/
│   ├── model_comparison/
│   │   ├── fixed_sweep/
│   │   └── tuned_selection/
│   ├── temporal_analysis/
│   ├── implicit_ablation/
│   ├── checkpoints/
│   │   ├── fixed_sweep/
│   │   ├── tuned_selection/
│   │   ├── temporal_analysis/
│   │   └── implicit_ablation/
│   ├── final/
│   └── figures/
├── report/
├── presentation/
├── .gitignore
├── requirements.txt
└── README.md
```

The project's agreed main directories remain unchanged. Only additional **experiment scripts** and **results subdirectories** have been introduced to make each research task independently runnable and keep outputs from overwriting one another.

**Fresh-start guarantee:** This ZIP contains no downloaded MovieLens files, no result tables, no saved plots, no trained checkpoints, and no generated Python caches. The notebook extracts it to a newly created Colab workspace. The first four experiments run independently. The final test only reads the selected validation checkpoints and does not retrain the models.

**When merging branches:** The source files can be reconciled under the same `src/` and `experiments/` directories. Do not commit generated `data/ml-100k/` or `results/` output data. Preserve the common model interfaces and execute tests after integration.
