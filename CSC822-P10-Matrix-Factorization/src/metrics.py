
import numpy as np


def calculate_rmse(actual, predicted, clip=True):
    """
    Calculate Root Mean Square Error.

    Parameters
    ----------
    actual : array-like
        Ground-truth ratings.

    predicted : array-like
        Model predictions.

    clip : bool
        If True, clip predictions to [1, 5].

    Returns
    -------
    float
        RMSE value.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError(
            "Inputs must have matching nonempty shapes"
        )

    if not (
        np.all(np.isfinite(actual))
        and np.all(np.isfinite(predicted))
    ):
        raise ValueError(
            "Inputs must contain only finite numbers"
        )

    if clip:
        predicted = np.clip(predicted, 1.0, 5.0)

    squared_errors = (actual - predicted) ** 2

    return float(np.sqrt(np.mean(squared_errors)))


if __name__ == "__main__":
    actual = [5, 4, 2]
    predicted = [4.5, 3, 3]

    rmse = calculate_rmse(actual, predicted)

    print(f"RMSE = {rmse:.4f}")
