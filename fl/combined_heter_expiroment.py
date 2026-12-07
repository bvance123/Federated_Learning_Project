"""
Combined label-noise and feature-distribution-shift experiment.

Run from the federated-learning project root:
    python -m combined_heterogeneity_experiment --seeds 0 1 2 --noise-rates 0.0 0.2 0.4

Full experiment:
    python -m combined_heterogeneity_experiment

This imports the existing training/evaluation implementation from
noise_expiroments.py. It does not modify the original experiment module.

Conditions:
  1. label_noise_only:
       One hospital has noisy TRAINING labels.
  2. label_noise_plus_shift:
       Same noisy hospital, plus a feature-distribution shift applied to
       every split (train/validation/test) of a second hospital.

The feature shift is applied to continuous UCI heart-disease features only.
The default indices assume the standard 13-feature UCI Cleveland ordering:
  0 age, 3 resting blood pressure, 4 cholesterol,
  7 maximum heart rate, 9 ST depression (oldpeak).

IMPORTANT:
Verify that fl.data.load_center preserves this feature ordering. If your
preprocessing reorders or removes columns, update SHIFT_FEATURES accordingly.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import noise_expiroments as base
from eval.metrics import auroc
from fl.client import local_update, predict
from fl.model import Model, get_weights, set_weights
from fl.server import aggregate


# Hospital IDs from FLamby Fed-Heart-Disease.
DEFAULT_NOISY_CENTER = 2       # Switzerland
DEFAULT_SHIFTED_CENTER = 3     # Long Beach VA

# Continuous feature columns under the standard UCI 13-feature ordering.
SHIFT_FEATURES = (0, 3, 4, 7, 9)

# Add this many local training-set standard deviations to each selected
# feature. This is a controlled covariate/domain shift, not label corruption.
DEFAULT_SHIFT_STRENGTH = 0.75

METHOD_LABELS = {
    "local_only": "Local only",
    "fedavg": "FedAvg",
    "personal_fixed_mu_0.01": "Personal μ=0.01",
    "personal_fixed_mu_0.1": "Personal μ=0.1",
    "personal_fixed_mu_1": "Personal μ=1.0",
    "personal_adaptive": "Adaptive μ",
}

METRICS = ("auroc", "sensitivity", "ece", "brier")
METRIC_COLUMNS = [
    "condition", "noise_rate", "noisy_center", "shifted_center",
    "shift_strength", "method", "center", "seed", "n_test", "mu",
    "auroc", "sensitivity", "ece", "brier",
]
SUMMARY_COLUMNS = [
    "condition", "noise_rate", "noisy_center", "shifted_center",
    "shift_strength", "method", "center", "n_seeds",
    "auroc_mean", "auroc_std",
    "sensitivity_mean", "sensitivity_std",
    "ece_mean", "ece_std",
    "brier_mean", "brier_std",
]
MU_HISTORY_COLUMNS = [
    "condition", "noise_rate", "noisy_center", "shifted_center",
    "shift_strength", "seed", "round", "center", "mu",
    "local_val_auroc", "global_val_auroc",
]


def set_seed(seed):
    base.set_reproducible_seed(seed)


def shift_one_split(split, train_std, shift_strength, feature_indices):
    """Return a shifted copy of an (X, y) split; labels are never modified."""
    X, y = split
    X_shifted = X.clone().detach()

    if X_shifted.ndim != 2:
        raise ValueError(f"Expected 2-D feature tensor, got shape {tuple(X_shifted.shape)}")

    for feature_idx in feature_indices:
        if feature_idx < 0 or feature_idx >= X_shifted.shape[1]:
            raise IndexError(
                f"Shift feature index {feature_idx} is invalid for "
                f"{X_shifted.shape[1]} input features."
            )
        scale = train_std[feature_idx]
        X_shifted[:, feature_idx] += shift_strength * scale

    return X_shifted, y.clone().detach()


def apply_feature_distribution_shift(data, shifted_center, shift_strength):
    """
    Shift selected continuous features for one hospital across all splits.

    The offset is computed from that hospital's TRAIN split and then applied
    unchanged to train, validation, and test. Labels and sample counts remain
    unchanged. This avoids creating a train/test preprocessing mismatch.
    """
    if shift_strength == 0:
        return data

    train_X, _ = data[shifted_center]["train"]
    train_std = torch.std(train_X, dim=0, unbiased=False)
    train_std = torch.where(train_std > 1e-8, train_std, torch.ones_like(train_std))

    for split_name in ("train", "val", "test"):
        data[shifted_center][split_name] = shift_one_split(
            data[shifted_center][split_name],
            train_std,
            shift_strength,
            SHIFT_FEATURES,
        )

    return data


def load_condition_data(seed, noise_rate, noisy_center, shifted_center, shift_strength, condition):
    """Load matched splits and optionally apply the second source of heterogeneity."""
    data = base.load_heterogeneous_data(seed, noise_rate, noisy_center)

    if condition == "label_noise_plus_shift":
        data = apply_feature_distribution_shift(
            data,
            shifted_center=shifted_center,
            shift_strength=shift_strength,
        )

    return data


def run_adaptive_personal_with_history(data, seed):
    """
    Same adaptive-μ rule as noise_expiroments.run_adaptive_personal,
    but retain each hospital's μ and validation scores at every round.
    """
    set_seed(seed)
    global_weights = get_weights(Model())

    local_models = base.run_local_only(
        data,
        epochs=base.LOCAL_EPOCHS,
        lr=base.LR,
        batch_size=base.BATCH_SIZE,
        seed=seed,
    )

    local_val_auc = {}
    for center in base.CENTERS:
        X_val, y_val = data[center]["val"]
        local_val_auc[center] = auroc(
            y_val,
            predict(get_weights(local_models[center]), X_val),
        )

    personal_weights = {
        center: {key: value.clone() for key, value in global_weights.items()}
        for center in base.CENTERS
    }
    mu = {center: 0.1 for center in base.CENTERS}
    history = []

    for round_index in range(base.N_ROUNDS):
        # Standard FedAvg global update.
        updates = []
        counts = []
        for center in base.CENTERS:
            model = Model()
            set_weights(model, global_weights)
            updated = local_update(
                model,
                global_weights,
                data[center]["train"],
                mu=0.0,
                epochs=base.LOCAL_EPOCHS,
                lr=base.LR,
                batch_size=base.BATCH_SIZE,
            )
            updates.append(updated)
            counts.append(len(data[center]["train"][1]))

        global_weights = aggregate(updates, counts)

        # Compare the global model against the local-only validation baseline.
        global_val_auc = {}
        for center in base.CENTERS:
            X_val, y_val = data[center]["val"]
            global_val_auc[center] = auroc(y_val, predict(global_weights, X_val))

        # Preserve the adaptation rule from the existing implementation.
        if round_index >= 5:
            for center in base.CENTERS:
                local_score = local_val_auc[center]
                global_score = global_val_auc[center]
                if not math.isnan(global_score) and not math.isnan(local_score):
                    if global_score >= local_score:
                        mu[center] *= 2.0
                    else:
                        mu[center] /= 2.0
                    mu[center] = min(max(mu[center], 0.01), 1.0)

        for center in base.CENTERS:
            model = Model()
            personal_weights[center] = local_update(
                model,
                global_weights,
                data[center]["train"],
                mu=mu[center],
                epochs=base.LOCAL_EPOCHS,
                lr=base.LR,
                batch_size=base.BATCH_SIZE,
                init_weights=personal_weights[center],
            )

            history.append({
                "round": round_index + 1,
                "center": center,
                "mu": float(mu[center]),
                "local_val_auroc": float(local_val_auc[center]),
                "global_val_auroc": float(global_val_auc[center]),
            })

    return personal_weights, mu, history


def tag_rows(rows, condition, noise_rate, noisy_center, shifted_center, shift_strength):
    tagged = []
    for row in rows:
        output = dict(row)
        output.update({
            "condition": condition,
            "noise_rate": noise_rate,
            "noisy_center": noisy_center,
            "shifted_center": shifted_center if condition == "label_noise_plus_shift" else -1,
            "shift_strength": shift_strength if condition == "label_noise_plus_shift" else 0.0,
        })
        tagged.append({column: output.get(column, "") for column in METRIC_COLUMNS})
    return tagged


def summarize_metrics(rows, output_path):
    keys = (
        "condition", "noise_rate", "noisy_center", "shifted_center",
        "shift_strength", "method", "center",
    )
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)

    summary = []
    for key, group in sorted(groups.items(), key=str):
        item = dict(zip(keys, key))
        item["n_seeds"] = len(group)
        for metric in METRICS:
            values = np.asarray([float(row[metric]) for row in group], dtype=float)
            values = values[np.isfinite(values)]
            item[f"{metric}_mean"] = float(np.mean(values)) if len(values) else float("nan")
            item[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        summary.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary)


def plot_results(summary_path, mu_history_path, output_dir, noisy_center, shifted_center):
    df = pd.read_csv(summary_path)
    figures = Path(output_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    methods = [method for method in METHOD_LABELS if method in set(df["method"])]
    condition_labels = {
        "label_noise_only": "Label noise only",
        "label_noise_plus_shift": "Label noise + feature shift",
    }

    # Per-hospital AUROC: each subplot is an evaluated hospital.
    for condition in condition_labels:
        subset = df[df["condition"] == condition]
        if subset.empty:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
        for ax, center in zip(axes.ravel(), base.CENTERS):
            center_df = subset[subset["center"] == center]
            for method in methods:
                part = center_df[center_df["method"] == method].sort_values("noise_rate")
                if part.empty:
                    continue
                x = part["noise_rate"].to_numpy() * 100
                y = part["auroc_mean"].to_numpy()
                std = part["auroc_std"].fillna(0).to_numpy()
                ax.plot(x, y, marker="o", linewidth=1.8,
                        label=METHOD_LABELS[method])
                ax.fill_between(x, y - std, y + std, alpha=0.12)
            ax.set_title(base.NAMES[center])
            ax.set_xlabel("Noisy hospital training-label corruption (%)")
            ax.set_ylabel("Test AUROC")
            ax.grid(alpha=0.25)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=3, loc="lower center", frameon=False)
        fig.suptitle(
            f"Per-Hospital AUROC: {condition_labels[condition]}\n"
            f"Noisy hospital: {base.NAMES[noisy_center]}"
            + (
                f" | Shifted hospital: {base.NAMES[shifted_center]}"
                if condition == "label_noise_plus_shift" else ""
            )
        )
        fig.tight_layout(rect=(0, 0.09, 1, 0.93))
        path = figures / f"{condition}_per_hospital_auroc.png"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    # Aggregate AUROC across all hospitals.
    aggregate = df[df["center"] == -1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for condition, label in condition_labels.items():
        condition_df = aggregate[aggregate["condition"] == condition]
        for method in methods:
            part = condition_df[condition_df["method"] == method].sort_values("noise_rate")
            if part.empty:
                continue
            ax.plot(
                part["noise_rate"] * 100,
                part["auroc_mean"],
                marker="o",
                linewidth=1.8,
                linestyle="-" if condition == "label_noise_only" else "--",
                label=f"{label}: {METHOD_LABELS[method]}",
            )
    ax.set_xlabel("Noisy hospital training-label corruption (%)")
    ax.set_ylabel("Aggregate test AUROC")
    ax.set_title("Aggregate AUROC: Control vs Combined Heterogeneity")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncols=2)
    fig.tight_layout()
    path = figures / "aggregate_auroc_control_vs_combined.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")

    # Adaptive μ trajectory, averaged across seeds for each hospital.
    history = pd.read_csv(mu_history_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, condition in zip(axes, ("label_noise_only", "label_noise_plus_shift")):
        part_condition = history[history["condition"] == condition]
        for center in base.CENTERS:
            part = part_condition[part_condition["center"] == center]
            if part.empty:
                continue
            grouped = part.groupby("round")["mu"].agg(["mean", "std"]).reset_index()
            ax.plot(
                grouped["round"], grouped["mean"], marker="o",
                linewidth=1.8, label=base.NAMES[center],
            )
            std = grouped["std"].fillna(0).to_numpy()
            mean = grouped["mean"].to_numpy()
            ax.fill_between(grouped["round"], mean - std, mean + std, alpha=0.12)
        ax.set_title(condition_labels[condition])
        ax.set_xlabel("Communication round")
        ax.set_yscale("log")
        ax.set_ylabel("Adaptive μ (log scale)")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False)
    fig.suptitle("Adaptive μ by Hospital")
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    path = figures / "adaptive_mu_trajectories.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")

    # Direct adaptive-minus-FedAvg AUROC difference for each hospital.
    comparison = df[df["center"] != -1].pivot_table(
        index=["condition", "noise_rate", "center"],
        columns="method",
        values="auroc_mean",
    ).reset_index()
    if "personal_adaptive" in comparison and "fedavg" in comparison:
        comparison["adaptive_minus_fedavg_auroc"] = (
            comparison["personal_adaptive"] - comparison["fedavg"]
        )
        comparison.to_csv(
            Path(output_dir) / "adaptive_minus_fedavg_by_hospital.csv",
            index=False,
        )


def run_experiment(args):
    base.N_ROUNDS = args.rounds
    args.results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = args.results_dir / "combined_heterogeneity_metrics.csv"
    summary_path = args.results_dir / "combined_heterogeneity_summary.csv"
    mu_history_path = args.results_dir / "combined_adaptive_mu_history.csv"

    for path in (metrics_path, summary_path, mu_history_path):
        if path.exists():
            path.unlink()

    all_rows = []
    all_mu_rows = []

    conditions = ("label_noise_only", "label_noise_plus_shift")

    for condition in conditions:
        for noise_rate in args.noise_rates:
            for seed in args.seeds:
                print(
                    f"Condition={condition}, seed={seed}, "
                    f"noise={noise_rate:.0%}, "
                    f"noisy={base.NAMES[args.noisy_center]}, "
                    f"shifted={base.NAMES[args.shifted_center] if condition == 'label_noise_plus_shift' else 'None'}"
                )

                data = load_condition_data(
                    seed=seed,
                    noise_rate=noise_rate,
                    noisy_center=args.noisy_center,
                    shifted_center=args.shifted_center,
                    shift_strength=args.shift_strength,
                    condition=condition,
                )

                # Local-only baseline.
                set_seed(seed)
                local_models = base.run_local_only(
                    data,
                    epochs=base.LOCAL_EPOCHS,
                    lr=base.LR,
                    batch_size=base.BATCH_SIZE,
                    seed=seed,
                )
                rows = tag_rows(
                    base.evaluate_models("local_only", local_models, data, seed, noise_rate),
                    condition, noise_rate, args.noisy_center,
                    args.shifted_center, args.shift_strength,
                )

                # FedAvg baseline.
                fedavg_models = base.run_fedavg(data, seed)
                rows += tag_rows(
                    base.evaluate_models("fedavg", fedavg_models, data, seed, noise_rate),
                    condition, noise_rate, args.noisy_center,
                    args.shifted_center, args.shift_strength,
                )

                # Fixed personalization baselines.
                for fixed_mu in (0.01, 0.1, 1.0):
                    personal_models = base.run_fixed_personal(data, seed, fixed_mu)
                    method = f"personal_fixed_mu_{fixed_mu:g}"
                    rows += tag_rows(
                        base.evaluate_fixed_personal(
                            method, personal_models, data, seed, noise_rate, fixed_mu
                        ),
                        condition, noise_rate, args.noisy_center,
                        args.shifted_center, args.shift_strength,
                    )

                # Adaptive personalization, retaining round-by-round μ.
                adaptive_models, final_mu, history = run_adaptive_personal_with_history(
                    data, seed
                )
                rows += tag_rows(
                    base.evaluate_fixed_personal(
                        "personal_adaptive",
                        adaptive_models,
                        data,
                        seed,
                        noise_rate,
                        float(np.mean(list(final_mu.values()))),
                    ),
                    condition, noise_rate, args.noisy_center,
                    args.shifted_center, args.shift_strength,
                )

                for item in history:
                    all_mu_rows.append({
                        "condition": condition,
                        "noise_rate": noise_rate,
                        "noisy_center": args.noisy_center,
                        "shifted_center": (
                            args.shifted_center
                            if condition == "label_noise_plus_shift" else -1
                        ),
                        "shift_strength": (
                            args.shift_strength
                            if condition == "label_noise_plus_shift" else 0.0
                        ),
                        "seed": seed,
                        **item,
                    })

                with metrics_path.open("a", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
                    if handle.tell() == 0:
                        writer.writeheader()
                    writer.writerows(rows)

                all_rows.extend(rows)

    summarize_metrics(all_rows, summary_path)

    with mu_history_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MU_HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(all_mu_rows)

    print(f"Saved seed-level metrics: {metrics_path}")
    print(f"Saved summary metrics: {summary_path}")
    print(f"Saved adaptive μ history: {mu_history_path}")

    plot_results(
        summary_path,
        mu_history_path,
        args.results_dir,
        args.noisy_center,
        args.shifted_center,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare adaptive personalization under label noise and feature shift."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30)))
    parser.add_argument(
        "--noise-rates", type=float, nargs="+",
        default=[0.0, 0.10, 0.20, 0.30, 0.40],
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--noisy-center", type=int, default=DEFAULT_NOISY_CENTER,
                        choices=base.CENTERS)
    parser.add_argument("--shifted-center", type=int, default=DEFAULT_SHIFTED_CENTER,
                        choices=base.CENTERS)
    parser.add_argument("--shift-strength", type=float, default=DEFAULT_SHIFT_STRENGTH)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results/combined_heterogeneity"))
    return parser


def main():
    args = parse_args().parse_args()
    if args.noisy_center == args.shifted_center:
        raise ValueError("--noisy-center and --shifted-center must be different hospitals.")
    if not 0.0 <= args.shift_strength <= 3.0:
        raise ValueError("--shift-strength must be between 0 and 3 standard deviations.")
    run_experiment(args)


if __name__ == "__main__":
    main()
