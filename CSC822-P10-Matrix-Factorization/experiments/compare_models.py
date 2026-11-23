"""Run the complete project on the official u1 split.

Usage: python -m experiments.compare_models
"""

import argparse
from experiments.common import evaluate, plot_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--no-test", action="store_true", help="Explore validation only")
    args = parser.parse_args()
    if any(f < 1 for f in args.factors) or len(set(args.factors)) != len(args.factors):
        parser.error("Factors must be distinct positive integers")
    rows, final = evaluate(factors=args.factors, seed=args.seed, fold=args.fold,
                           max_epochs=args.max_epochs, patience=args.patience,
                           lr=args.learning_rate, reg=args.regularization,
                           use_test=not args.no_test)
    plot_sweep(rows)
    print("Selected checkpoints (one per model):", flush=True)
    for row in final:
        print(row, flush=True)


if __name__ == "__main__":
    main()
