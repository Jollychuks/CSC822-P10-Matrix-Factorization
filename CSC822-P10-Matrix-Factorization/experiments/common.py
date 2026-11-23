"""Shared evaluation: tune on validation; evaluate test once per chosen model."""

import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import PROJECT_ROOT, prepare_data
from src.metrics import calculate_rmse
from src.models import MatrixFactorization

RESULTS = PROJECT_ROOT / "results"
VARIANTS = ("basic", "bias", "implicit", "temporal")


def evaluate(variants=VARIANTS, factors=(5, 10, 20), seed=42,
             max_epochs=50, patience=7, lr=0.005, reg=0.05, fold=1,
             use_test=True):
    train, val, test = prepare_data(seed=seed, fold=fold)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "figures").mkdir(exist_ok=True)
    rows = []
    selected = {}
    for name in variants:
        if name not in VARIANTS:
            raise ValueError(f"Unknown variant {name}")
        for f in factors:
            started = time.perf_counter()
            model = MatrixFactorization(variant=name, factors=f,
                                        learning_rate=lr, regularization=reg,
                                        max_epochs=max_epochs, patience=patience,
                                        seed=seed).fit(train, val)
            row = {"variant": name, "factors": f, "validation_rmse": model.best_val_rmse,
                   "best_epoch": model.best_epoch, "seconds": round(time.perf_counter() - started, 2)}
            rows.append(row)
            if name not in selected or row["validation_rmse"] < selected[name][0]["validation_rmse"]:
                selected[name] = (row, model)
            print(f"{name:9s} f={f:3d} val={model.best_val_rmse:.4f} "
                  f"epoch={model.best_epoch} elapsed={row['seconds']}s", flush=True)

    with (RESULTS / "validation_sweep.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    final = []
    # Baseline has exactly the same train-only mean and split as every model.
    mean = float(train["rating"].mean())
    baseline = {"variant": "global_mean", "factors": 0,
                "validation_rmse": calculate_rmse(val["rating"], np.full(len(val), mean)),
                "best_epoch": 0, "test_rmse": ""}
    if use_test:
        baseline["test_rmse"] = calculate_rmse(test["rating"], np.full(len(test), mean))
    final.append(baseline)
    for name, (row, model) in selected.items():
        final.append({"variant": name, "factors": row["factors"],
                      "validation_rmse": row["validation_rmse"],
                      "best_epoch": row["best_epoch"],
                      "test_rmse": calculate_rmse(test["rating"], model.predict(test)) if use_test else ""})
    with (RESULTS / "selected_models.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(final[0]))
        writer.writeheader()
        writer.writerows(final)

    config = {"dataset": "MovieLens-100K", "official_fold": fold,
              "train_count": len(train), "validation_count": len(val), "test_count": len(test),
              "split_seed": seed, "initialization_seed": seed, "factors": list(factors),
              "variants": list(variants), "learning_rate": lr, "regularization": reg,
              "max_epochs": max_epochs, "patience": patience,
              "selection": "minimum validation RMSE across factor counts; checkpoint at best validation epoch",
              "test_policy": "evaluate selected checkpoints once" if use_test else "test untouched",
              "clip_predictions_to": [1, 5], "implicit_history": "training ratings only",
              "temporal_drift": "signed absolute day deviation /365 to power 0.4"}
    (RESULTS / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return rows, final


def plot_sweep(rows, destination="factor_sweep.png"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in dict.fromkeys(row["variant"] for row in rows):
        group = sorted((r for r in rows if r["variant"] == name), key=lambda r: r["factors"])
        ax.plot([r["factors"] for r in group],
                [r["validation_rmse"] for r in group], marker="o", label=name)
    ax.set(xlabel="Latent factors", ylabel="Validation RMSE (lower is better)",
           title="MovieLens-100K, official u1 split")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / destination, dpi=180)
    plt.close(fig)
