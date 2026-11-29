# MovieLens-100K data

The dataset is intentionally not redistributed with this repository.

From the repository root, run:

```bash
python Scripts/download_data.py
```

The script creates `data/ml-100k/` containing `u.data`, `u1.base`, `u1.test` and the other official files.
All experiments use fold 1 and the same 72,000/8,000/20,000 training/validation/test split by default, using split seed 42.
`data/ml-100k/` is ignored by Git.
