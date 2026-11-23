
from pathlib import Path

import numpy as np
import pandas as pd


# Project root is one directory above src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "ml-100k"

COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def load_ratings(filepath):
    """
    Load a MovieLens-100K ratings file.
    Convert user and movie IDs from 1-based to 0-based.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {filepath}\n"
            "Run: python scripts/download_data.py"
        )

    ratings = pd.read_csv(
        filepath,
        sep="\t",
        header=None,
        names=COLUMNS,
        dtype=np.int64
    )

    # Validate ratings before using the data.
    if ratings.isnull().any().any():
        raise ValueError("Missing fields found in ratings")

    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")

    if ratings.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate user-movie pairs found")

    # Convert IDs to Python zero-based indexing.
    ratings["user_id"] -= 1
    ratings["item_id"] -= 1

    return ratings


def prepare_data(seed=42, fold=1):
    """
    Use the official 80/20 MovieLens split.

    Reserve 8,000 ratings from the official training
    data for validation, leaving 72,000 for training.

    Preserve at least one training rating for every
    user and item present in the official base file.
    """
    if fold not in (1, 2, 3, 4, 5):
        raise ValueError("Fold must be between 1 and 5")

    base = load_ratings(DATA_DIR / f"u{fold}.base")
    test = load_ratings(DATA_DIR / f"u{fold}.test")

    rng = np.random.default_rng(seed)
    target_val = int(len(base) * 0.10)

    # Count training interactions per user and movie.
    user_counts = np.bincount(base["user_id"].to_numpy())
    item_counts = np.bincount(base["item_id"].to_numpy())

    pairs = base[["user_id", "item_id"]].to_numpy()

    validation_indices = []

    # Randomly select validation observations while
    # keeping users and items represented in training.
    for idx in rng.permutation(len(base)):
        user, item = pairs[idx]

        if user_counts[user] > 1 and item_counts[item] > 1:
            validation_indices.append(idx)

            user_counts[user] -= 1
            item_counts[item] -= 1

            if len(validation_indices) == target_val:
                break

    if len(validation_indices) != target_val:
        raise RuntimeError(
            "Could not create the required validation split"
        )

    validation = base.iloc[validation_indices].copy()
    train = base.drop(index=validation_indices).copy()

    train = train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # Ensure the official test records are not in base.
    base_pairs = pd.MultiIndex.from_frame(
        base[["user_id", "item_id"]]
    )

    test_pairs = pd.MultiIndex.from_frame(
        test[["user_id", "item_id"]]
    )

    if len(base_pairs.intersection(test_pairs)) != 0:
        raise ValueError("Official train/test overlap found")

    return train, validation, test


if __name__ == "__main__":
    train, val, test = prepare_data()

    print("=== MovieLens-100K Dataset ===")
    print(f"Training ratings:   {len(train)}")
    print(f"Validation ratings: {len(val)}")
    print(f"Testing ratings:    {len(test)}")

    print("\nUnique users in training:",
          train["user_id"].nunique())

    print("Unique movies in training:",
          train["item_id"].nunique())

    print("\nTraining rating mean:",
          round(train["rating"].mean(), 4))

    print("\nTraining sample:")
    print(train.head())
