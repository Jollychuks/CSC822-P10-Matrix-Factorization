"""Tune learning rate and regularization at the validation-best factor count.

By default, factor counts are read from the fixed-sweep validation CSV.
Use --factors N to tune at an explicitly selected count without that CSV.
The tuning fits and checkpoints are entirely new and separate from the sweep.
The held-out test set is never evaluated here.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.data_loader import prepare_data
from src.metrics import calculate_rmse
from experiments.compare_models import (
    VARIANTS, experiment_fingerprint, plot_learning_curves,
    results_path, save_csv, train_and_record,
)


SWEEP_CSV = "results/model_comparison/fixed_sweep/validation_sweep.csv"
OUTPUT_DIR = "results/model_comparison/tuned_selection"
CACHE_DIR = "results/checkpoints/tuned_selection"


def best_factors_from_sweep(csv_file, variants=VARIANTS):
    """Return one selected factor per model, using fixed-sweep validation RMSE."""
    path = results_path(csv_file)
    if not path.is_file():
        raise FileNotFoundError(
            f"Fixed-sweep results not found: {path}. Run "
            "python -m experiments.factor_sweep, or pass --factors N."
        )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = {}
    for variant in variants:
        candidates = [r for r in rows if r.get("variant") == variant]
        if not candidates:
            raise ValueError(f"No fixed-sweep results for {variant}: {path}")
        candidates.sort(key=lambda r: (float(r["validation_rmse"]), int(r["factors"])))
        chosen = candidates[0]
        selected[variant] = (int(chosen["factors"]), float(chosen["validation_rmse"]))
    return selected


def tune(variants=VARIANTS, sweep_file=SWEEP_CSV, factors=None,
         learning_rates=(0.003, 0.005, 0.01),
         regularizations=(0.02, 0.05, 0.1), seed=42, split_seed=42,
         max_epochs=200, patience=30, output_dir=OUTPUT_DIR, cache_dir=CACHE_DIR):
    """Independent SGD tuning. Only factor choices, not weights, come from sweep."""
    variants = tuple(variants)
    if factors is None:
        factor_config = best_factors_from_sweep(sweep_file, variants)
        factor_source = str(sweep_file)
    else:
        if int(factors) < 1:
            raise ValueError("factors must be positive")
        factor_config = {variant: (int(factors), None) for variant in variants}
        factor_source = "explicit --factors"

    print("Selected factor counts:", flush=True)
    for variant in variants:
        print(f"  {variant:9s} {factor_config[variant][0]}", flush=True)

    train, val, test = prepare_data(seed=split_seed, fold=1)
    digest = experiment_fingerprint(train, val)
    out = results_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = results_path(cache_dir)

    tuning_rows = []
    chosen_models = {}
    final_rows = [{
        "variant": "global_mean", "factors": 0, "learning_rate": "",
        "regularization": "", "seed": "", "best_epoch": 0,
        "validation_rmse": calculate_rmse(val["rating"],
                                          np.full(len(val), float(train["rating"].mean()))),
        "test_rmse": "",
    }]
    for variant in variants:
        factor = factor_config[variant][0]
        best = None
        for lr in learning_rates:
            for reg in regularizations:
                row, model = train_and_record(
                    variant, factor, lr, reg, max_epochs, patience, seed,
                    train, val, "online", ckpt, digest
                )
                tuning_rows.append(row)
                if best is None or row["validation_rmse"] < best[0]["validation_rmse"]:
                    best = (row, model)
        chosen_models[variant] = best
        row = best[0]
        final_rows.append({
            "variant": variant,
            "factors": row["factors"],
            "learning_rate": row["learning_rate"],
            "regularization": row["regularization"],
            "seed": row["seed"],
            "best_epoch": row["best_epoch"],
            "validation_rmse": row["validation_rmse"],
            "test_rmse": "",
        })
        print(f"SELECTED {variant:9s} f={factor} "
              f"lr={row['learning_rate']:.3g} reg={row['regularization']:.3g} "
              f"val={row['validation_rmse']:.6f}", flush=True)

    save_csv(out / "hyperparameter_tuning.csv", tuning_rows, list(tuning_rows[0]))
    save_csv(out / "selected_models.csv", final_rows, list(final_rows[0]))
    save_csv(out / "validation_sweep.csv", [r for r, _ in chosen_models.values()],
             list(tuning_rows[0]))
    plot_learning_curves(chosen_models, out)

    config = {
        "dataset": "MovieLens-100K", "official_fold": 1,
        "train_count": len(train), "validation_count": len(val), "test_count": len(test),
        "model_seed": seed, "split_seed": split_seed, "variants": list(variants),
        "factors": {v: factor_config[v][0] for v in variants},
        "factor_selection_source": factor_source,
        "fixed_sweep_validation_rmse": {v: factor_config[v][1] for v in variants},
        "hyperparameter_tuning": True,
        "learning_rates": list(learning_rates),
        "regularizations": list(regularizations),
        "max_epochs": max_epochs, "early_stopping_patience": patience,
        "implicit_update_mode": "online", "test_evaluated": False,
        "selection": "one factor per model from fixed validation sweep; "
                     "minimum tuned validation RMSE; best-epoch checkpoint",
        "experiment_digest": digest, "cache_folder": str(cache_dir),
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"TUNING COMPLETE: {out}", flush=True)
    return tuning_rows, final_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--sweep-file", default=SWEEP_CSV)
    p.add_argument("--factors", type=int, default=None,
                   help="Explicit common factor count; bypass fixed-sweep CSV")
    p.add_argument("--learning-rates", type=float, nargs="+", default=[0.003, 0.005, 0.01])
    p.add_argument("--regularizations", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--cache-dir", default=CACHE_DIR)
    a = p.parse_args()
    tune(variants=a.variants, sweep_file=a.sweep_file, factors=a.factors,
         learning_rates=a.learning_rates, regularizations=a.regularizations,
         seed=a.seed, split_seed=a.split_seed,
         max_epochs=a.max_epochs, patience=a.patience,
         output_dir=a.output_dir, cache_dir=a.cache_dir)


if __name__ == "__main__":
    main()
