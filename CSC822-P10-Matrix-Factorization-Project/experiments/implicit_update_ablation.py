"""Compare exact per-rating SVD++ SGD against the old delayed-update approximation.

Both use identical data, factor count, seed, learning rate and regularization.
Only the implicit update schedule changes; the test set is never scored.
"""

import argparse
import csv
from pathlib import Path
from src.data_loader import prepare_data
from experiments.compare_models import build_model, results_path


def run(factors=20, max_epochs=200, patience=30, lr=0.005, reg=0.05,
        seed=42, output_dir="results/implicit_ablation"):
    train, val, _ = prepare_data(seed=42, fold=1)
    results = []
    target = results_path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for mode in ("online", "delayed"):
        model = build_model("implicit", factors, lr, reg, max_epochs,
                            patience, seed, mode).fit(train, val)
        results.append({"mode": mode, "factors": factors,
                        "learning_rate": lr, "regularization": reg,
                        "seed": seed, "best_epoch": model.best_epoch,
                        "validation_rmse": model.best_val_rmse})
        print(results[-1], flush=True)
    with (target / "implicit_update_ablation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("Online minus delayed validation RMSE:",
          round(results[0]["validation_rmse"] - results[1]["validation_rmse"], 6))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/implicit_ablation")
    args = parser.parse_args()
    run(factors=args.factors, max_epochs=args.max_epochs, patience=args.patience,
        lr=args.learning_rate, reg=args.regularization,
        seed=args.seed, output_dir=args.output_dir)
