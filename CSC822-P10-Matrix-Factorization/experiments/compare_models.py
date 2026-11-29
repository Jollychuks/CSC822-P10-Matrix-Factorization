"""Compare Koren et al. (2009) models on a fixed MovieLens-100K validation split.

Defaults match the team leader's comparison protocol. Test RMSE is computed
ONLY with --final-test after model selection is complete.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import PROJECT_ROOT, prepare_data
from src.metrics import calculate_rmse
from src.mf_basic import BasicMF
from src.mf_bias import BiasMF
from src.mf_implicit import ImplicitMF
from src.mf_temporal import TemporalMF

VARIANTS = ("basic", "bias", "implicit", "temporal")
MODEL_CLASSES = {
    "basic": BasicMF,
    "bias": BiasMF,
    "implicit": ImplicitMF,
    "temporal": TemporalMF,
}
DEFAULT_FACTORS = (5, 10, 20, 40, 80)
DEFAULT_SEEDS = (11, 21, 42, 73, 101)


def results_path(folder):
    path = Path(folder)
    return path if path.is_absolute() else PROJECT_ROOT / path


def save_csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_model(variant, factors, lr, reg, max_epochs, patience, seed,
                implicit_mode="online"):
    kwargs = dict(factors=int(factors), learning_rate=float(lr),
                  regularization=float(reg), max_epochs=max_epochs,
                  patience=patience, seed=int(seed))
    if variant == "implicit":
        kwargs["update_mode"] = implicit_mode
    return MODEL_CLASSES[variant](**kwargs)


def train_and_record(variant, factors, lr, reg, max_epochs, patience,
                     seed, train, val, implicit_mode):
    started = time.perf_counter()
    model = build_model(variant, factors, lr, reg, max_epochs, patience,
                        seed, implicit_mode).fit(train, val)
    row = {
        "variant": variant, "factors": int(factors),
        "learning_rate": float(lr), "regularization": float(reg),
        "seed": int(seed), "best_epoch": int(model.best_epoch),
        "validation_rmse": float(model.best_val_rmse),
        "seconds": round(time.perf_counter() - started, 2),
        "implicit_update": implicit_mode if variant == "implicit" else "not_applicable",
    }
    print(f"{variant:9s} f={factors:3d} lr={lr:.3g} reg={reg:.3g} "
          f"seed={seed:3d} val={row['validation_rmse']:.4f} "
          f"epoch={row['best_epoch']:3d} time={row['seconds']}s", flush=True)
    return row, model


def plot_sweep(rows, destination="figure4_validation_comparison.png",
               output_dir="results"):
    target = results_path(output_dir) / "figures"
    target.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for name in dict.fromkeys(r["variant"] for r in rows):
        matches = sorted((r for r in rows if r["variant"] == name),
                         key=lambda r: r["factors"])
        ax.plot([r["factors"] for r in matches],
                [r["validation_rmse"] for r in matches], marker="o", label=name)
    ax.set(xlabel="Number of latent factors", ylabel="Validation RMSE (lower is better)",
           title="MovieLens-100K: Figure 4-style factor comparison")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(target / destination, dpi=180)
    plt.close(fig)


def plot_learning_curves(selected, output_dir):
    target = results_path(output_dir)
    target.joinpath("figures").mkdir(parents=True, exist_ok=True)
    columns = ("variant", "factors", "epoch", "train_rmse", "validation_rmse")
    rows = []
    n = len(selected)
    fig, axes = plt.subplots(n, 1, figsize=(7.4, max(3.4, n * 2.7)), squeeze=False)
    for ax, (name, (chosen, model)) in zip(axes.flat, selected.items()):
        epochs = np.arange(1, len(model.history_rmse) + 1)
        ax.plot(epochs, model.history_train_rmse, label="Training")
        ax.plot(epochs, model.history_rmse, label="Validation")
        ax.axvline(model.best_epoch, color="gray", linestyle=":", label="Best epoch")
        ax.set(title=f"{name}: {chosen['factors']} factors", xlabel="Epoch", ylabel="RMSE")
        ax.grid(alpha=0.2)
        ax.legend()
        for epoch, t, v in zip(epochs, model.history_train_rmse, model.history_rmse):
            rows.append(dict(variant=name, factors=chosen["factors"],
                             epoch=int(epoch), train_rmse=float(t),
                             validation_rmse=float(v)))
    fig.tight_layout()
    fig.savefig(target / "figures" / "learning_curves.png", dpi=180)
    plt.close(fig)
    save_csv(target / "learning_curves.csv", rows, columns)


def evaluate(variants=VARIANTS, factors=DEFAULT_FACTORS, seed=42,
             max_epochs=200, patience=30, lr=0.005, reg=0.05,
             fold=1, use_test=False, output_dir="results", split_seed=42,
             tune=False, learning_rates=(0.003, 0.005, 0.01),
             regularizations=(0.02, 0.05, 0.1), tuning_factors=(20,),
             stability=False, stability_seeds=DEFAULT_SEEDS,
             implicit_mode="online"):
    """Tune on validation, sweep factor counts, optionally repeat five seeds.

    Splitting is fixed by `split_seed`, independently of model initialization
    `seed`. Different model seeds NEVER change which observations are held out.
    """
    variants = tuple(variants)
    factors = tuple(factors)
    if not variants or any(v not in VARIANTS for v in variants):
        raise ValueError("Choose at least one known variant")
    if not factors or min(factors) < 1 or len(set(factors)) != len(factors):
        raise ValueError("Factor counts must be distinct positive integers")
    train, val, test = prepare_data(seed=split_seed, fold=fold)
    target = results_path(output_dir)
    (target / "figures").mkdir(parents=True, exist_ok=True)
    config_by_variant = {v: (float(lr), float(reg)) for v in variants}
    tuning_rows = []

    if tune:
        for variant in variants:
            candidates = []
            for f in tuning_factors:
                for lrate in learning_rates:
                    for penalty in regularizations:
                        row, _ = train_and_record(
                            variant, f, lrate, penalty, max_epochs, patience,
                            seed, train, val, implicit_mode
                        )
                        tuning_rows.append(row)
                        candidates.append(row)
            selected = min(candidates, key=lambda x: x["validation_rmse"])
            config_by_variant[variant] = (
                selected["learning_rate"], selected["regularization"]
            )
        save_csv(target / "hyperparameter_tuning.csv", tuning_rows,
                 list(tuning_rows[0]))

    rows = []
    selected = {}
    for variant in variants:
        chosen_lr, chosen_reg = config_by_variant[variant]
        for f in factors:
            row, model = train_and_record(
                variant, f, chosen_lr, chosen_reg, max_epochs, patience,
                seed, train, val, implicit_mode
            )
            rows.append(row)
            if (variant not in selected or
                    row["validation_rmse"] < selected[variant][0]["validation_rmse"]):
                selected[variant] = row, model
    save_csv(target / "validation_sweep.csv", rows, list(rows[0]))
    plot_sweep(rows, output_dir=target)
    plot_learning_curves(selected, target)

    stability_rows, stability_summary = [], []
    if stability:
        for variant, (chosen, _) in selected.items():
            for init_seed in stability_seeds:
                row, _ = train_and_record(
                    variant, chosen["factors"], chosen["learning_rate"],
                    chosen["regularization"], max_epochs, patience,
                    init_seed, train, val, implicit_mode
                )
                stability_rows.append(row)
            scores = [r["validation_rmse"] for r in stability_rows
                      if r["variant"] == variant]
            stability_summary.append({
                "variant": variant, "factors": chosen["factors"],
                "learning_rate": chosen["learning_rate"],
                "regularization": chosen["regularization"],
                "n_seeds": len(scores),
                "mean_validation_rmse": float(np.mean(scores)),
                "std_validation_rmse": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
            })
        save_csv(target / "seed_stability.csv", stability_rows, list(stability_rows[0]))
        save_csv(target / "seed_stability_summary.csv", stability_summary,
                 list(stability_summary[0]))

    global_mean = float(train["rating"].mean())
    final = [{
        "variant": "global_mean", "factors": 0,
        "learning_rate": "", "regularization": "", "seed": "",
        "validation_rmse": calculate_rmse(val["rating"],
                                         np.full(len(val), global_mean)),
        "best_epoch": 0,
        "test_rmse": (calculate_rmse(test["rating"],
                                     np.full(len(test), global_mean)) if use_test else ""),
    }]
    for variant, (chosen, model) in selected.items():
        final.append({
            "variant": variant, "factors": chosen["factors"],
            "learning_rate": chosen["learning_rate"],
            "regularization": chosen["regularization"],
            "seed": seed, "validation_rmse": chosen["validation_rmse"],
            "best_epoch": chosen["best_epoch"],
            "test_rmse": (calculate_rmse(test["rating"], model.predict(test))
                          if use_test else ""),
        })
    save_csv(target / "selected_models.csv", final, list(final[0]))
    config = dict(dataset="MovieLens-100K", official_fold=fold,
                  train_count=len(train), validation_count=len(val),
                  test_count=len(test), split_seed=split_seed, model_seed=seed,
                  factors=list(factors), variants=list(variants),
                  default_learning_rate=lr, default_regularization=reg,
                  hyperparameter_tuning=tune,
                  learning_rates=list(learning_rates) if tune else [],
                  regularizations=list(regularizations) if tune else [],
                  tuning_factors=list(tuning_factors) if tune else [],
                  selected_hyperparameters=config_by_variant,
                  max_epochs=max_epochs, early_stopping_patience=patience,
                  stability=stability,
                  stability_seeds=list(stability_seeds) if stability else [],
                  implicit_update_mode=implicit_mode,
                  test_evaluated=bool(use_test),
                  selection="minimum validation RMSE; restore best epoch weights",
                  implicit_histories="unique training interactions only",
                  prediction_clipping="[1,5] using shared metric")
    (target / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return rows, final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--factors", nargs="+", type=int, default=list(DEFAULT_FACTORS))
    parser.add_argument("--seed", type=int, default=42, help="Initialization seed")
    parser.add_argument("--split-seed", type=int, default=42, help="Fixed validation split seed")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--tune", action="store_true", help="Search LR/reg on validation only")
    parser.add_argument("--learning-rates", nargs="+", type=float,
                        default=[0.003, 0.005, 0.01])
    parser.add_argument("--regularizations", nargs="+", type=float,
                        default=[0.02, 0.05, 0.1])
    parser.add_argument("--tuning-factors", nargs="+", type=int, default=[20])
    parser.add_argument("--stability", action="store_true", help="Five fixed seeds on selected models")
    parser.add_argument("--stability-seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--implicit-mode", choices=["online", "delayed"], default="online")
    parser.add_argument("--final-test", action="store_true",
                        help="Evaluate the official test exactly once after choices are frozen")
    parser.add_argument("--output-dir", default="results", help="Destination relative to project root")
    args = parser.parse_args()
    rows, final = evaluate(
        variants=args.variants, factors=args.factors, seed=args.seed,
        split_seed=args.split_seed, max_epochs=args.max_epochs,
        patience=args.patience, lr=args.learning_rate, reg=args.regularization,
        fold=args.fold, use_test=args.final_test, output_dir=args.output_dir,
        tune=args.tune, learning_rates=args.learning_rates,
        regularizations=args.regularizations, tuning_factors=args.tuning_factors,
        stability=args.stability, stability_seeds=args.stability_seeds,
        implicit_mode=args.implicit_mode,
    )
    print("\nSelected models:")
    for row in final:
        print(row)
    if not args.final_test:
        print("Official test set was not evaluated. Use --final-test only after selection is final.")


if __name__ == "__main__":
    main()
