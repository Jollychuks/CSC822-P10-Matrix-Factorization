"""Compare Koren et al. (2009) models on a fixed MovieLens-100K validation split.

Defaults match the team's comparison protocol. This module performs
validation-only experiments; final test scoring has a separate command.
"""

import argparse
import hashlib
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
DEFAULT_CACHE_DIR = "results/checkpoints"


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



def experiment_fingerprint(train, val):
    """Identify the exact input observations and the current model code.

    Old results cannot silently be reused if the split or implementation
    changes, even when the requested hyperparameters are identical.
    """
    digest = hashlib.sha256()
    columns = ["user_id", "item_id", "rating", "timestamp"]
    for frame in (train, val):
        values = frame[columns].to_numpy(dtype=np.int64, copy=True)
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    for filename in ("mf_basic.py", "mf_bias.py", "mf_implicit.py",
                     "mf_temporal.py", "fast_kernels.py", "metrics.py"):
        path = PROJECT_ROOT / "src" / filename
        digest.update(filename.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def get_cache_key(experiment_digest, variant, factors, lr, reg,
                  max_epochs, patience, seed, implicit_mode):
    config = dict(data_and_code=experiment_digest, variant=variant,
                  factors=int(factors), lr=float(lr), reg=float(reg),
                  max_epochs=int(max_epochs), patience=int(patience),
                  seed=int(seed), implicit_mode=implicit_mode)
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest(), config


def load_cached_model(folder, model, train, validation):
    """Restore the trained checkpoint and learning curves, without training."""
    metadata_path = folder.with_suffix(".json")
    weights_path = folder.with_suffix(".npz")
    if not metadata_path.is_file() or not weights_path.is_file():
        return None
    meta = json.loads(metadata_path.read_text())
    rng = np.random.default_rng(model.seed)
    users, items, ratings, timestamps = model._arrays(train)
    model._initialize(train, users, items, ratings, timestamps, rng)
    with np.load(weights_path, allow_pickle=False) as data:
        for name in model._parameters():
            old = getattr(model, name)
            new = data[name]
            if old.shape != new.shape:
                raise ValueError("Checkpoint parameter shape mismatch: " + name)
            setattr(model, name, new.copy())
    model.best_val_rmse = float(meta["best_val_rmse"])
    model.best_epoch = int(meta["best_epoch"])
    model.history_rmse = list(meta["history_rmse"])
    model.history_train_rmse = list(meta["history_train_rmse"])
    score = calculate_rmse(validation["rating"], model.predict(validation))
    if not np.isclose(score, model.best_val_rmse, atol=1e-9, rtol=1e-9):
        raise ValueError("Checkpoint verification failed; do not reuse this cache")
    return model


def save_cached_model(folder, model):
    """Write weights first and metadata last, so incomplete runs are ignored."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    weights = {name: getattr(model, name) for name in model._parameters()}
    np.savez_compressed(folder.with_suffix(".npz"), **weights)
    meta = dict(best_val_rmse=float(model.best_val_rmse),
                best_epoch=int(model.best_epoch),
                history_rmse=[float(x) for x in model.history_rmse],
                history_train_rmse=[float(x) for x in model.history_train_rmse])
    folder.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

def train_and_record(variant, factors, lr, reg, max_epochs, patience,
                     seed, train, val, implicit_mode, cache_dir=None,
                     experiment_digest=None, force_retrain=False):
    started = time.perf_counter()
    model = build_model(variant, factors, lr, reg, max_epochs, patience,
                        seed, implicit_mode)
    # Report progress during long fits, not only when the entire fit finishes.
    model.progress_every = 20
    print(f"START {variant:9s} factors={factors:3d} lr={lr:.3g} "
          f"reg={reg:.3g} seed={seed} "
          f"(max {max_epochs} epochs, patience {patience})", flush=True)
    hit = False
    key = None
    if cache_dir is not None:
        key, _ = get_cache_key(experiment_digest, variant, factors, lr, reg,
                               max_epochs, patience, seed, implicit_mode)
        if not force_retrain:
            restored = load_cached_model(Path(cache_dir) / key, model, train, val)
            hit = restored is not None
    if not hit:
        model.fit(train, val)
        if cache_dir is not None:
            save_cached_model(Path(cache_dir) / key, model)
    row = {
        "variant": variant, "factors": int(factors),
        "learning_rate": float(lr), "regularization": float(reg),
        "seed": int(seed), "best_epoch": int(model.best_epoch),
        "validation_rmse": float(model.best_val_rmse),
        "seconds": round(time.perf_counter() - started, 2),
        "cached": hit,
        "implicit_update": implicit_mode if variant == "implicit" else "not_applicable",
    }
    status = "cached" if hit else "trained"
    print(f"{variant:9s} f={factors:3d} lr={lr:.3g} reg={reg:.3g} "
          f"seed={seed:3d} val={row['validation_rmse']:.4f} "
          f"epoch={row['best_epoch']:3d} [{status}] "
          f"time={row['seconds']}s", flush=True)
    return row, model


def plot_sweep(rows, destination="figure4_comparison.png",
               output_dir="results/model_comparison"):
    # All final publication-ready figures live in the shared results/figures folder.
    target = PROJECT_ROOT / "results" / "figures"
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
    figure_dir = PROJECT_ROOT / "results" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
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
    fig.savefig(figure_dir / ("learning_curves.png" if target.name == "model_comparison"
                              else f"{target.name}_learning_curves.png"), dpi=180)
    plt.close(fig)
    save_csv(target / "learning_curves.csv", rows, columns)


def evaluate(variants=VARIANTS, factors=DEFAULT_FACTORS, seed=42,
             max_epochs=200, patience=30, lr=0.005, reg=0.05,
             fold=1, use_test=False, output_dir="results/model_comparison", split_seed=42,
             tune=False, learning_rates=(0.003, 0.005, 0.01),
             regularizations=(0.02, 0.05, 0.1), tuning_factors=(20,),
             implicit_mode="online", cache_dir=DEFAULT_CACHE_DIR,
             force_retrain=False):
    """Run validation tuning and factor comparisons with seed 42 by default.

    Model initialization and the official validation split use fixed seeds.
    The official test is never scored here; use final_evaluation separately.
    """
    if use_test:
        raise ValueError("Held-out test scoring is only available through "
                         "experiments.final_evaluation using frozen checkpoints")
    variants = tuple(variants)
    factors = tuple(factors)
    if not variants or any(v not in VARIANTS for v in variants):
        raise ValueError("Choose at least one known variant")
    if not factors or min(factors) < 1 or len(set(factors)) != len(factors):
        raise ValueError("Factor counts must be distinct positive integers")
    train, val, test = prepare_data(seed=split_seed, fold=fold)
    print(f"DATA: MovieLens-100K fold {fold}: "
          f"train={len(train):,}, validation={len(val):,}, "
          f"held-out test={len(test):,}; seed={seed}, split seed={split_seed}",
          flush=True)
    experiment_digest = experiment_fingerprint(train, val)
    cache_path = results_path(cache_dir) if cache_dir else None
    target = results_path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    config_by_variant = {v: (float(lr), float(reg)) for v in variants}
    tuning_rows = []

    if tune:
        print(f"TUNING: {len(variants)} variants × {len(tuning_factors)} factor counts "
              f"× {len(learning_rates)} learning rates "
              f"× {len(regularizations)} regularization values", flush=True)
        for variant in variants:
            candidates = []
            for f in tuning_factors:
                for lrate in learning_rates:
                    for penalty in regularizations:
                        row, _ = train_and_record(
                            variant, f, lrate, penalty, max_epochs, patience,
                            seed, train, val, implicit_mode,
                            cache_path, experiment_digest, force_retrain
                        )
                        tuning_rows.append(row)
                        candidates.append(row)
            selected = min(candidates, key=lambda x: x["validation_rmse"])
            config_by_variant[variant] = (
                selected["learning_rate"], selected["regularization"]
            )
        save_csv(target / "hyperparameter_tuning.csv", tuning_rows,
                 list(tuning_rows[0]))
        print("TUNING DONE: saved hyperparameter_tuning.csv", flush=True)
        for variant in variants:
            print(f"    {variant}: selected lr={config_by_variant[variant][0]}, "
                  f"reg={config_by_variant[variant][1]}", flush=True)

    print(f"FACTOR SWEEP: {len(variants)} models × {len(factors)} factors "
          f"= {len(variants) * len(factors)} configurations", flush=True)
    rows = []
    selected = {}
    for variant in variants:
        chosen_lr, chosen_reg = config_by_variant[variant]
        for f in factors:
            row, model = train_and_record(
                variant, f, chosen_lr, chosen_reg, max_epochs, patience,
                seed, train, val, implicit_mode,
                cache_path, experiment_digest, force_retrain
            )
            rows.append(row)
            if (variant not in selected or
                    row["validation_rmse"] < selected[variant][0]["validation_rmse"]):
                selected[variant] = row, model
    save_csv(target / "validation_sweep.csv", rows, list(rows[0]))

    # Explicitly test the central Figure 4 claim: lower RMSE for bias versus
    # plain MF, then implicit feedback versus bias MF at identical factor counts.
    if set(("basic", "bias", "implicit")).issubset(set(variants)):
        by_pair = {(r["variant"], r["factors"]): r for r in rows}
        ordering_rows = []
        for factor in factors:
            basic = by_pair[("basic", factor)]["validation_rmse"]
            bias = by_pair[("bias", factor)]["validation_rmse"]
            implicit = by_pair[("implicit", factor)]["validation_rmse"]
            record = dict(factors=factor, basic_validation_rmse=basic,
                          bias_validation_rmse=bias,
                          implicit_validation_rmse=implicit,
                          bias_better_than_basic=bias < basic,
                          implicit_better_than_bias=implicit < bias,
                          paper_ordering_reproduced=implicit < bias < basic)
            if "temporal" in variants:
                temporal = by_pair[("temporal", factor)]["validation_rmse"]
                record["temporal_validation_rmse"] = temporal
                record["temporal_better_than_bias"] = temporal < bias
            ordering_rows.append(record)
        save_csv(target / "paper_ordering.csv", ordering_rows, list(ordering_rows[0]))
        summary = dict(
            number_of_factor_counts=len(ordering_rows),
            bias_improved_counts=sum(r["bias_better_than_basic"] for r in ordering_rows),
            implicit_improved_counts=sum(r["implicit_better_than_bias"] for r in ordering_rows),
            paper_ordering_reproduced_counts=sum(r["paper_ordering_reproduced"] for r in ordering_rows),
            comparison=("validation RMSE at equal factor counts with independent per-model tuning"
                        if tune else "validation RMSE at equal factor counts with shared fixed learning rate and regularization"),
            original_netflix_rmse_comparison="numerical RMSE not directly comparable to MovieLens-100K",
        )
        if "temporal" in variants:
            summary["temporal_improved_counts"] = sum(r["temporal_better_than_bias"] for r in ordering_rows)
        (target / "reproduction_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"FIGURE 4 CLAIM: bias improved at {summary['bias_improved_counts']}/{len(factors)} factor counts; "
              f"implicit improved at {summary['implicit_improved_counts']}/{len(factors)}; "
              f"full plain > bias > implicit ordering at "
              f"{summary['paper_ordering_reproduced_counts']}/{len(factors)}", flush=True)
    if target.name == "model_comparison":
        figure_name = "figure4_comparison.png"
    elif target.name == "temporal_analysis":
        figure_name = "temporal_comparison.png"
    else:
        figure_name = target.name + "_factor_comparison.png"
    plot_sweep(rows, destination=figure_name, output_dir=target)
    plot_learning_curves(selected, target)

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
                  implicit_update_mode=implicit_mode,
                  test_evaluated=bool(use_test),
                  selection="minimum validation RMSE; restore best epoch weights",
                  implicit_histories="unique training interactions only",
                  prediction_clipping="[1,5] using shared metric",
                  experiment_digest=experiment_digest,
                  cache_folder=str(cache_dir) if cache_dir else None,
                  cache_key_includes="training and validation data plus model source code",
                  force_retrain=force_retrain)
    (target / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"DONE: saved results to {target}", flush=True)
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
    parser.add_argument("--implicit-mode", choices=["online", "delayed"], default="online")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR,
                        help="Shared persistent cache of exact model checkpoints")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Ignore cached runs and overwrite their checkpoints")
    parser.add_argument("--final-test", action="store_true",
                        help="Blocked here; use experiments.final_evaluation")
    parser.add_argument("--output-dir", default="results/model_comparison", help="Destination relative to project root")
    args = parser.parse_args()
    if args.final_test:
        parser.error("Final testing is separate. Run python -m experiments.final_evaluation "
                     "after freezing validation-selected models.")
    rows, final = evaluate(
        variants=args.variants, factors=args.factors, seed=args.seed,
        split_seed=args.split_seed, max_epochs=args.max_epochs,
        patience=args.patience, lr=args.learning_rate, reg=args.regularization,
        fold=args.fold, use_test=args.final_test, output_dir=args.output_dir,
        tune=args.tune, learning_rates=args.learning_rates,
        regularizations=args.regularizations, tuning_factors=args.tuning_factors,
        implicit_mode=args.implicit_mode,
        cache_dir=None if args.no_cache else args.cache_dir,
        force_retrain=args.force_retrain,
    )
    print("\nSelected models:")
    for row in final:
        print(row)
    if not args.final_test:
        print("Official test set was not evaluated. After freezing validation selections, run python -m experiments.final_evaluation.")


if __name__ == "__main__":
    main()
