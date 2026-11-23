"""Is a drifting user bias helpful relative to the same static bias model?"""

import argparse
from experiments.common import evaluate, plot_sweep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--no-test", action="store_true")
    args = parser.parse_args()
    rows, final = evaluate(variants=("bias", "temporal"), factors=args.factors,
                           max_epochs=args.max_epochs, use_test=not args.no_test)
    plot_sweep(rows, destination="temporal_comparison.png")
    for row in final:
        print(row)
