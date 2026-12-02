"""Compare exact per-rating SVD++ SGD against the old delayed-update approximation.

Both use identical data, factor count, seed, learning rate and regularization.
Only the implicit update schedule changes; the test set is never scored.
"""

import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from src.data_loader import prepare_data
from experiments.compare_models import (
    experiment_fingerprint, train_and_record, results_path, DEFAULT_CACHE_DIR,
)


def run(factors=20, max_epochs=200, patience=30, lr=0.005, reg=0.05,
        seed=42, split_seed=42, output_dir="results/implicit_ablation",
        cache_dir="results/checkpoints/implicit_ablation"):
    train, val, _ = prepare_data(seed=split_seed, fold=1)
    results = []
    digest = experiment_fingerprint(train, val)
    target = results_path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for mode in ("online", "delayed"):
        row, model = train_and_record(
            "implicit", factors, lr, reg, max_epochs, patience,
            seed, train, val, mode, results_path(cache_dir), digest,
        )
        results.append({"mode": mode, "factors": factors,
                        "learning_rate": lr, "regularization": reg,
                        "seed": seed, "best_epoch": model.best_epoch,
                        "validation_rmse": model.best_val_rmse,
                        "cached": row["cached"]})
        print(results[-1], flush=True)
    with (target / "implicit_update_ablation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Per-rating SGD", "Delayed update"],
           [row["validation_rmse"] for row in results])
    ax.set(ylabel="Validation RMSE (lower is better)",
           title="SVD++ implicit-factor update comparison")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    figure_dir = results_path("results/figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "implicit_update_comparison.png", dpi=180)
    plt.close(fig)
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
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--cache-dir", default="results/checkpoints/implicit_ablation")
    parser.add_argument("--output-dir", default="results/implicit_ablation")
    args = parser.parse_args()
    run(factors=args.factors, max_epochs=args.max_epochs, patience=args.patience,
        lr=args.learning_rate, reg=args.regularization,
        seed=args.seed, split_seed=args.split_seed, output_dir=args.output_dir,
        cache_dir=args.cache_dir)
