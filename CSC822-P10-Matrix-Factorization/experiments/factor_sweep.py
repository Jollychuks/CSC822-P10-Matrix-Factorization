"""Plot factor-count validation RMSE without touching the official test split."""

import argparse
from experiments.common import evaluate, plot_sweep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--max-epochs", type=int, default=50)
    args = parser.parse_args()
    rows, _ = evaluate(factors=args.factors, max_epochs=args.max_epochs, use_test=False)
    plot_sweep(rows)
