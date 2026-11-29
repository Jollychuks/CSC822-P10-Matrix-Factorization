"""Is a drifting user bias helpful relative to the same static bias model?"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data_loader import prepare_data
from experiments.compare_models import evaluate, plot_sweep, results_path


def summarize_timestamps(train, output_dir="results/temporal"):
    """Describe only training timestamps, including per-user rating spans."""
    target = results_path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "figures").mkdir(exist_ok=True)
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
    fig.savefig(target / "figures" / "user_rating_span_days.png", dpi=180)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--test", action="store_true", help="Evaluate test only after choosing settings")
    args = parser.parse_args()
    train, _, _ = prepare_data(seed=42, fold=1)
    print("Training timestamp summary:", summarize_timestamps(train))
    rows, final = evaluate(variants=("bias", "temporal"), factors=args.factors,
                           max_epochs=args.max_epochs, use_test=args.test,
                           output_dir="results/temporal")
    plot_sweep(rows, destination="temporal_comparison.png", output_dir="results/temporal")
    for row in final:
        print(row)
