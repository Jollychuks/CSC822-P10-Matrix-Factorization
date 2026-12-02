"""Standalone model-selection experiment (no dependence on fixed factor sweep).

Team-aligned LR/reg grid search at 80 factors. Official test set untouched.
Save the chosen checkpoints for the later, separate final evaluation.
"""
import argparse
from experiments.compare_models import evaluate

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", default=["basic", "bias", "implicit", "temporal"],
                   choices=["basic", "bias", "implicit", "temporal"])
    p.add_argument("--factors", type=int, default=80,
                   help="Factor count for tuned final models (team sweep includes 80)")
    p.add_argument("--learning-rates", type=float, nargs="+", default=[0.003, 0.005, 0.01])
    p.add_argument("--regularizations", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--output-dir", default="results/model_comparison/tuned_selection")
    p.add_argument("--cache-dir", default="results/checkpoints/tuned_selection")
    a = p.parse_args()
    _, selected = evaluate(variants=a.variants, factors=(a.factors,),
        seed=a.seed, split_seed=a.split_seed, max_epochs=a.max_epochs,
        patience=a.patience, lr=0.005, reg=0.05, tune=True,
        learning_rates=a.learning_rates, regularizations=a.regularizations,
        tuning_factors=(a.factors,), output_dir=a.output_dir,
        cache_dir=a.cache_dir, use_test=False)
    print("\nTUNING COMPLETE. Validation-selected models:", flush=True)
    for row in selected: print(row, flush=True)

if __name__ == "__main__":
    main()
