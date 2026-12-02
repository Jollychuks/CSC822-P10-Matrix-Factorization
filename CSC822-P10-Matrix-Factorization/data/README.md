# Data

The public MovieLens-100K dataset is not bundled. Run from the repository root:

```bash
python Scripts/download_data.py
```

The files are placed under `data/ml-100k/`. The shared loader uses the official `u1.base` and `u1.test` split and holds out 8,000 of the 80,000 base ratings for validation (split seed 42).
