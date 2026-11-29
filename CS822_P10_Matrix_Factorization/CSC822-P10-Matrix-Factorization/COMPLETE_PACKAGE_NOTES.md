# Complete-package notes

This is the **complete source directory** reconstructed from the supplied original `feature-project` ZIP plus the supplied `Member2_Review_Updates` ZIP.

**Modified existing source/docs files:**
- `src/mf_implicit.py`
- `experiments/compare_models.py`
- `experiments/factor_sweep.py`
- `experiments/README.md`
- root `README.md` (updated how-to-run guide)
- `results/README.md` (separates archived prior outputs)

**Added:**
- `experiments/implicit_update_ablation.py`
- `tests/test_mf_implicit.py`
- `MEMBER2_UPDATE_NOTES.md`
- `COMPLETE_PACKAGE_NOTES.md`
- `data/README.md`, `report/README.md`, and `presentation/README.md`
- `.gitkeep` files so the agreed folders are preserved in Git

**Preserved unchanged:** all original `src/mf_basic.py`, `src/mf_bias.py`, `src/mf_temporal.py`, data loader, metrics, baseline, `Scripts/download_data.py`, `tests/test_models.py`, and existing Git metadata rules.

**Archived, not deleted:** original `results/` CSV, JSON and figures are under `results/archived_pre_update/`. These were produced before the online-SGD correction, so they should not be cited as new results.

**Excluded:** MovieLens dataset bytes (downloader handles them), Python bytecode, caches, and prior temporary test outputs.

**To update the existing GitHub `Jolly` branch:** only copy modified/added files into the existing repository. Don't overwrite someone else's current changes just because the full ZIP includes an earlier snapshot of their files.
