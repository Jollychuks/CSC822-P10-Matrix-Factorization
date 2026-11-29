
import numpy as np

from src.data_loader import prepare_data
from src.metrics import calculate_rmse


def main():
    # Load the shared dataset split.
    train, val, test = prepare_data(seed=42, fold=1)

    # Calculate the global mean from TRAINING data only.
    global_mean = train["rating"].mean()

    # Predict the same rating for each record.
    train_predictions = np.full(
        len(train), global_mean
    )

    val_predictions = np.full(
        len(val), global_mean
    )

    # Evaluate on training and validation.
    train_rmse = calculate_rmse(
        train["rating"], train_predictions
    )

    val_rmse = calculate_rmse(
        val["rating"], val_predictions
    )

    print("=== Global Mean Baseline ===")

    print(f"Global mean rating: {global_mean:.4f}")
    print(f"Training RMSE:      {train_rmse:.4f}")
    print(f"Validation RMSE:    {val_rmse:.4f}")

    print("\nTest ratings are reserved for final evaluation.")


if __name__ == "__main__":
    main()
