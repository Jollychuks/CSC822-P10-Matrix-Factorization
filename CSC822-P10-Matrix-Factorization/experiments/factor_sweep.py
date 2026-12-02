"""Validation-only Figure 4-style factor sweep (official test untouched)."""

import argparse
from experiments.compare_models import DEFAULT_FACTORS, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["basic", "bias", "implicit", "temporal"])
    parser.add_argument("--factors", type=int, nargs="+", default=list(DEFAULT_FACTORS))
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42, help="Model initialization seed")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Fixed validation split seed")
    parser.add_argument("--implicit-mode", choices=["online", "delayed"], default="online")
    parser.add_argument("--output-dir", default="results/model_comparison/fixed_sweep")
    parser.add_argument("--cache-dir", default="results/checkpoints/fixed_sweep")
    args = parser.parse_args()
    evaluate(variants=args.variants, factors=args.factors, seed=args.seed,
             split_seed=args.split_seed,
             max_epochs=args.max_epochs, patience=args.patience,
             lr=args.learning_rate, reg=args.regularization,
             implicit_mode=args.implicit_mode,
             use_test=False, output_dir=args.output_dir, cache_dir=args.cache_dir)
