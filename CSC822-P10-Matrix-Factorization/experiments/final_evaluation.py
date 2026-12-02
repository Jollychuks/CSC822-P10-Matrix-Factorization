"""Evaluate frozen validation-selected checkpoints on the official test split ONCE.

Requires only completed tuned_selection validation outputs and corresponding checkpoints.
This command NEVER trains, tunes, or chooses settings by test RMSE.
"""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

from src.data_loader import prepare_data
from src.metrics import calculate_rmse
from experiments.compare_models import (results_path, build_model, experiment_fingerprint,
                                        get_cache_key, load_cached_model)


def evaluate_final(selection_dir="results/model_comparison/tuned_selection", output_dir="results/final"):
    selection = results_path(selection_dir)
    config_path = selection / "run_config.json"
    selected_path = selection / "selected_models.csv"
    if not config_path.exists() or not selected_path.exists():
        raise FileNotFoundError("Run the full validation comparison first")
    config = json.loads(config_path.read_text())
    if config.get("test_evaluated") or not config.get("hyperparameter_tuning"):
        raise ValueError("Expected finalized validation-only tuning results")
    if config.get("model_seed") != 42 or config.get("split_seed") != 42:
        raise ValueError("This project uses seed 42 for both training and split")
    out = results_path(output_dir)
    path = out / "test_results.csv"
    if path.exists():
        raise FileExistsError("Final results already exist. Do not repeatedly inspect test RMSE")
    train, val, test = prepare_data(seed=42, fold=int(config["official_fold"]))
    digest = experiment_fingerprint(train, val)
    if digest != config.get("experiment_digest"):
        raise ValueError("Training data or source code changed since validation")
    if (len(train), len(val), len(test)) != (72000, 8000, 20000):
        raise ValueError("Unexpected MovieLens-100K split sizes")
    with selected_path.open(newline="") as f:
        selection_rows = list(csv.DictReader(f))
    trained = [r for r in selection_rows if r["variant"] != "global_mean"]
    if {r["variant"] for r in trained} != {"basic", "bias", "implicit", "temporal"}:
        raise ValueError("Final evaluation requires all four model selections")

    # Check every selected checkpoint and validation RMSE before reading test scores.
    verified_models = []
    for chosen in trained:
        variant = chosen["variant"]
        f = int(chosen["factors"])
        lr, reg = float(chosen["learning_rate"]), float(chosen["regularization"])
        model = build_model(variant, f, lr, reg, int(config["max_epochs"]),
                            int(config["early_stopping_patience"]), 42,
                            config.get("implicit_update_mode", "online"))
        key, _ = get_cache_key(digest, variant, f, lr, reg,
                               config["max_epochs"], config["early_stopping_patience"],
                               42, config.get("implicit_update_mode", "online"))
        cache_base = config.get("cache_folder")
        if not cache_base:
            raise ValueError("Tuning run did not record a checkpoint directory")
        checkpoint = results_path(cache_base) / key
        restored = load_cached_model(checkpoint, model, train, val)
        if restored is None:
            raise FileNotFoundError(f"Missing frozen checkpoint for {variant}: {checkpoint}")
        if not np.isclose(restored.best_val_rmse, float(chosen["validation_rmse"]), atol=1e-9):
            raise ValueError("Frozen validation RMSE disagrees with model selection")
        verified_models.append((chosen, restored))

    out.mkdir(parents=True, exist_ok=True)
    train_mean = float(train["rating"].mean())
    result_rows = [{"variant": "global_mean", "factors": 0, "learning_rate": "",
                    "regularization": "", "seed": 42, "best_epoch": 0,
                    "validation_rmse": calculate_rmse(val["rating"],
                        np.full(len(val), train_mean)),
                    "test_rmse": calculate_rmse(test["rating"],
                        np.full(len(test), train_mean))}]
    for chosen, model in verified_models:
        result_rows.append({
            "variant": chosen["variant"], "factors": chosen["factors"],
            "learning_rate": chosen["learning_rate"],
            "regularization": chosen["regularization"], "seed": 42,
            "best_epoch": chosen["best_epoch"],
            "validation_rmse": float(chosen["validation_rmse"]),
            "test_rmse": calculate_rmse(test["rating"], model.predict(test)),
        })
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result_rows[0]))
        w.writeheader()
        w.writerows(result_rows)
    (out / "final_config.json").write_text(json.dumps({
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "selection_source": str(selection), "data_and_code_fingerprint": digest,
        "seed": 42, "official_fold": config["official_fold"],
        "test_count": len(test), "models_evaluated": [r["variant"] for r in trained],
        "policy": "Validation-selected frozen checkpoints; no test-based tuning",
    }, indent=2) + "\n")
    print("\nFINAL TEST RMSE (held-out official u1.test)", flush=True)
    for r in result_rows:
        print(f"{r['variant']:12s} val={r['validation_rmse']:.5f} "
              f"test={r['test_rmse']:.5f}", flush=True)
    print("Saved:", path, flush=True)
    return result_rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection-dir", default="results/model_comparison/tuned_selection")
    p.add_argument("--output-dir", default="results/final")
    a = p.parse_args()
    evaluate_final(a.selection_dir, a.output_dir)
