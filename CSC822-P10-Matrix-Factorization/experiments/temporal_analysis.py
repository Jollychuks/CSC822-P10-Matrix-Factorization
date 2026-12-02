"""Is a drifting user bias helpful relative to the same static bias model?"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data_loader import prepare_data
from experiments.compare_models import (
    DEFAULT_FACTORS, DEFAULT_CACHE_DIR, evaluate, plot_sweep, results_path,
    train_and_record, experiment_fingerprint,
)
from src.metrics import calculate_rmse
import csv


def summarize_timestamps(train, output_dir="results/temporal_analysis"):
    """Describe only training timestamps, including per-user rating spans."""
    target = results_path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    figure_dir = results_path("results/figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    per_user = train.groupby("user_id")["timestamp"].agg(["min", "max", "count"])
    span_days = (per_user["max"] - per_user["min"]) / 86400.0
    summary = {
        "source": "training ratings only (official u1.base minus validation)",
        "rating_count": len(train),
        "user_count": int(len(per_user)),
        "earliest_training_unix_timestamp": int(train.timestamp.min()),
        "latest_training_unix_timestamp": int(train.timestamp.max()),
        "median_ratings_per_user": float(per_user["count"].median()),
        "median_user_span_days": float(span_days.median()),
        "user_span_days_quartiles": [float(x) for x in np.quantile(span_days, [0.25, 0.75])],
        "users_with_span_under_one_day": int((span_days < 1).sum()),
    }
    (target / "timestamp_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(span_days, bins=30, color="#3b6ea8")
    ax.set(xlabel="Span from first to last training rating (days)",
           ylabel="Number of users", title="MovieLens-100K training timestamps")
    fig.tight_layout()
    fig.savefig(figure_dir / "timestamp_distribution.png", dpi=180)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=int, nargs="+", default=list(DEFAULT_FACTORS))
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42, help="Initialization seed")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Fixed validation split seed")
    parser.add_argument("--cache-dir", default="results/checkpoints/temporal_analysis")
    parser.add_argument("--tune", action="store_true",
                        help="Tune learning rate and regularization on validation")
    parser.add_argument("--final-test", action="store_true",
                        help="Blocked here; use experiments.final_evaluation after selection")
    parser.add_argument("--test", dest="final_test", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.final_test:
        parser.error("Final testing is separate. Run python -m experiments.final_evaluation "
                     "after freezing validation-selected models.")
    train, validation, _ = prepare_data(seed=args.split_seed, fold=1)
    print("Training timestamp summary:", summarize_timestamps(train))
    rows, final = evaluate(
        variants=("bias", "temporal"), factors=args.factors, seed=args.seed,
        split_seed=args.split_seed, max_epochs=args.max_epochs,
        patience=args.patience, lr=args.learning_rate,
        reg=args.regularization, tune=args.tune,
        use_test=False,
        output_dir="results/temporal_analysis", cache_dir=args.cache_dir,
    )
    output = results_path("results/temporal_analysis")
    # This is the independently validation-selected static-versus-temporal comparison.
    with (output / "temporal_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(final[0]))
        writer.writeheader()
        writer.writerows([r for r in final if r["variant"] in ("bias", "temporal")])
    # A matched-settings comparison controls factor count, LR, and regularization.
    bias = next(row for row in final if row["variant"] == "bias")
    matched = []
    digest = experiment_fingerprint(train, validation)
    for variant in ("bias", "temporal"):
        row, _ = train_and_record(
            variant, bias["factors"], bias["learning_rate"], bias["regularization"],
            args.max_epochs, args.patience, args.seed, train, validation, "online",
            results_path(args.cache_dir), digest
        )
        matched.append(row)
    with (output / "matched_temporal_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(matched[0]))
        writer.writeheader()
        writer.writerows(matched)
    print("Matched static vs temporal validation RMSE:",
          {r["variant"]: round(r["validation_rmse"], 6) for r in matched}, flush=True)
    for row in final:
        print(row)
