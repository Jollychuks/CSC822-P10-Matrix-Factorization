# Experimental outputs

All experiments will create result files and figures automatically when run.
`results/figures/` and other empty output folders are included for the agreed repository layout.

**Important:** `archived_pre_update/` contains outputs from the original ZIP before the Member 2 revision. They are **not** evidence of the new online-SGD implementation and must not be presented as new results.

New commands should use `--output-dir` to keep separate experiments organized:
- `results/implicit_quick/`: brief smoke test
- `results/validation_only/`: complete factor sweep
- `results/team_validation/`: comparison and five-seed validation
- `results/implicit_ablation/`: online versus delayed updates
- `results/final/`: official test evaluation only after validation choices are frozen

See `experiments/README.md` for exact commands and settings.
