"""Uniform label-noise experiment for local, FedAvg, and personalized models.

Run from the project root:
    python -m noise_expiroments

The experiment uses 30 seeds and noise rates 0, 0.10, 0.20, 0.30, 0.40 by
default. Use --seeds or --noise-rates for a smaller smoke run.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from eval.metrics import evaluate
from fl.baselines import run_local_only
from fl.client import local_update, predict
from fl.data import CENTERS, load_center
from fl.model import Model, get_weights, set_weights
from fl.server import aggregate


NAMES = {
    0: "Cleveland",
    1: "Hungary",
    2: "Switzerland",
    3: "Long Beach VA",
}
LR = 0.01
BATCH_SIZE = 32
LOCAL_EPOCHS = 1
N_ROUNDS = 20
DEFAULT_NOISE_RATES = [0.0, 0.10, 0.20, 0.30, 0.40]
DEFAULT_SEEDS = list(range(30))

METRIC_COLUMNS = [
    "method", "noise_rate", "center", "seed", "n_test", "mu",
    "auroc", "sensitivity", "ece", "brier",
]
SUMMARY_COLUMNS = [
    "method", "noise_rate", "center", "n_seeds",
    "auroc_mean", "auroc_std", "sensitivity_mean", "sensitivity_std",
    "ece_mean", "ece_std", "brier_mean", "brier_std",
]
HETEROGENEOUS_METRIC_COLUMNS = [
    "method", "noise_rate", "noisy_center", "center", "seed", "n_test", "mu",
    "auroc", "sensitivity", "ece", "brier",
]
HETEROGENEOUS_SUMMARY_COLUMNS = [
    "method", "noise_rate", "noisy_center", "center", "n_seeds",
    "auroc_mean", "auroc_std", "sensitivity_mean", "sensitivity_std",
    "ece_mean", "ece_std", "brier_mean", "brier_std",
]


def set_reproducible_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_noisy_data(seed, noise_rate):
    data = {}
    for center in CENTERS:
        train, val, test = load_center(
            center=center,
            seed=seed,
            noise_rate=noise_rate,
            noise_seed=1000 + seed * 10 + center,
        )
        data[center] = {"train": train, "val": val, "test": test}
    return data


def load_heterogeneous_data(seed, noise_rate, noisy_center):
    """Load clean data for every center except noisy_center."""
    data = {}
    for center in CENTERS:
        center_noise_rate = noise_rate if center == noisy_center else 0.0
        train, val, test = load_center(
            center=center,
            seed=seed,
            noise_rate=center_noise_rate,
            noise_seed=2000 + seed * 10 + center,
        )
        data[center] = {"train": train, "val": val, "test": test}
    return data


def evaluate_models(method, models, data, seed, noise_rate):
    rows = []
    all_y = []
    all_probs = []

    for center in CENTERS:
        X_test, y_test = data[center]["test"]
        if isinstance(models[center], dict):
            probs = predict(models[center], X_test)
        else:
            probs = predict(get_weights(models[center]), X_test)

        y_numpy = y_test.detach().cpu().numpy()
        probs_numpy = np.asarray(probs).reshape(-1)
        all_y.append(y_numpy)
        all_probs.append(probs_numpy)

        row = evaluate(method, center, seed, y_numpy, probs_numpy)
        row["noise_rate"] = noise_rate
        row = {column: row.get(column, "") for column in METRIC_COLUMNS}
        rows.append(row)

    aggregate_row = evaluate(
        method,
        -1,
        seed,
        np.concatenate(all_y),
        np.concatenate(all_probs),
    )
    aggregate_row["noise_rate"] = noise_rate
    aggregate_row = {
        column: aggregate_row.get(column, "")
        for column in METRIC_COLUMNS
    }
    rows.append(aggregate_row)
    return rows


def evaluate_fixed_personal(method, personal_models, data, seed, noise_rate, mu):
    rows = []
    all_y = []
    all_probs = []

    for center in CENTERS:
        X_test, y_test = data[center]["test"]
        probs = predict(personal_models[center], X_test)
        y_numpy = y_test.detach().cpu().numpy()
        probs_numpy = np.asarray(probs).reshape(-1)
        all_y.append(y_numpy)
        all_probs.append(probs_numpy)

        row = evaluate(method, center, seed, y_numpy, probs_numpy, mu=mu)
        row["noise_rate"] = noise_rate
        rows.append({column: row.get(column, "") for column in METRIC_COLUMNS})

    row = evaluate(
        method,
        -1,
        seed,
        np.concatenate(all_y),
        np.concatenate(all_probs),
        mu=mu,
    )
    row["noise_rate"] = noise_rate
    rows.append({column: row.get(column, "") for column in METRIC_COLUMNS})
    return rows


def run_fedavg(data, seed):
    set_reproducible_seed(seed)
    global_model = Model()
    global_weights = get_weights(global_model)
    clients = [
        {"name": NAMES[center], "train": data[center]["train"]}
        for center in CENTERS
    ]

    for _ in range(N_ROUNDS):
        updates = []
        counts = []
        for client in clients:
            model = Model()
            set_weights(model, global_weights)
            updated = local_update(
                model,
                global_weights,
                client["train"],
                mu=0.0,
                epochs=LOCAL_EPOCHS,
                lr=LR,
                batch_size=BATCH_SIZE,
            )
            updates.append(updated)
            counts.append(len(client["train"][1]))
        global_weights = aggregate(updates, counts)

    global_model = Model()
    set_weights(global_model, global_weights)
    return {center: global_model for center in CENTERS}


def run_fixed_personal(data, seed, mu):
    set_reproducible_seed(seed)
    global_weights = get_weights(Model())
    personal_weights = {
        center: {
            key: value.clone()
            for key, value in global_weights.items()
        }
        for center in CENTERS
    }

    for _ in range(N_ROUNDS):
        updates = []
        counts = []
        for center in CENTERS:
            model = Model()
            set_weights(model, global_weights)
            updated = local_update(
                model,
                global_weights,
                data[center]["train"],
                mu=0.0,
                epochs=LOCAL_EPOCHS,
                lr=LR,
                batch_size=BATCH_SIZE,
            )
            updates.append(updated)
            counts.append(len(data[center]["train"][1]))
        global_weights = aggregate(updates, counts)

        for center in CENTERS:
            model = Model()
            personal_weights[center] = local_update(
                model,
                global_weights,
                data[center]["train"],
                mu=mu,
                epochs=LOCAL_EPOCHS,
                lr=LR,
                batch_size=BATCH_SIZE,
                init_weights=personal_weights[center],
            )

    return personal_weights


def run_adaptive_personal(data, seed):
    set_reproducible_seed(seed)
    global_weights = get_weights(Model())

    local_val_auc = {}
    local_models = run_local_only(
        data,
        epochs=LOCAL_EPOCHS,
        lr=LR,
        batch_size=BATCH_SIZE,
        seed=seed,
    )
    from eval.metrics import auroc

    for center in CENTERS:
        X_val, y_val = data[center]["val"]
        probs = predict(get_weights(local_models[center]), X_val)
        local_val_auc[center] = auroc(y_val, probs)

    personal_weights = {
        center: {key: value.clone() for key, value in global_weights.items()}
        for center in CENTERS
    }
    mu = {center: 0.1 for center in CENTERS}

    for round_index in range(N_ROUNDS):
        updates = []
        counts = []
        for center in CENTERS:
            model = Model()
            set_weights(model, global_weights)
            updated = local_update(
                model,
                global_weights,
                data[center]["train"],
                mu=0.0,
                epochs=LOCAL_EPOCHS,
                lr=LR,
                batch_size=BATCH_SIZE,
            )
            updates.append(updated)
            counts.append(len(data[center]["train"][1]))
        global_weights = aggregate(updates, counts)

        global_auc = {}
        for center in CENTERS:
            X_val, y_val = data[center]["val"]
            probs = predict(global_weights, X_val)
            global_auc[center] = auroc(y_val, probs)

        if round_index >= 5:
            for center in CENTERS:
                local_score = local_val_auc[center]
                global_score = global_auc[center]
                if not math.isnan(global_score) and not math.isnan(local_score):
                    mu[center] = (
                        2.0 * mu[center]
                        if global_score >= local_score
                        else mu[center] / 2.0
                    )
                    mu[center] = min(max(mu[center], 0.01), 1.0)

        for center in CENTERS:
            model = Model()
            personal_weights[center] = local_update(
                model,
                global_weights,
                data[center]["train"],
                mu=mu[center],
                epochs=LOCAL_EPOCHS,
                lr=LR,
                batch_size=BATCH_SIZE,
                init_weights=personal_weights[center],
            )

    mean_mu = sum(mu.values()) / len(mu)
    return personal_weights, mu, mean_mu


def append_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def summarize(rows, output_path):
    grouped = {}
    for row in rows:
        key = (row["method"], row["noise_rate"], row["center"])
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (method, noise_rate, center), group in sorted(grouped.items(), key=str):
        summary_row = {
            "method": method,
            "noise_rate": noise_rate,
            "center": center,
            "n_seeds": len(group),
        }
        for metric in ("auroc", "sensitivity", "ece", "brier"):
            values = np.asarray([r[metric] for r in group], dtype=float)
            values = values[~np.isnan(values)]
            summary_row[f"{metric}_mean"] = (
                float(np.mean(values)) if len(values) else float("nan")
            )
            summary_row[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        summary_rows.append(summary_row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)


def summarize_heterogeneous(rows, output_path):
    grouped = {}
    for row in rows:
        key = (
            row["method"], row["noise_rate"],
            row["noisy_center"], row["center"],
        )
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (method, noise_rate, noisy_center, center), group in sorted(
        grouped.items(), key=str
    ):
        summary_row = {
            "method": method,
            "noise_rate": noise_rate,
            "noisy_center": noisy_center,
            "center": center,
            "n_seeds": len(group),
        }
        for metric in ("auroc", "sensitivity", "ece", "brier"):
            values = np.asarray([r[metric] for r in group], dtype=float)
            values = values[~np.isnan(values)]
            summary_row[f"{metric}_mean"] = (
                float(np.mean(values)) if len(values) else float("nan")
            )
            summary_row[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        summary_rows.append(summary_row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HETEROGENEOUS_SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)


def tag_heterogeneous_rows(rows, noisy_center, noise_rate):
    """Add Experiment B metadata to rows produced by a metric evaluator."""
    tagged = []
    for row in rows:
        tagged_row = dict(row)
        tagged_row["noisy_center"] = noisy_center
        tagged_row["noise_rate"] = noise_rate
        tagged.append({
            column: tagged_row.get(column, "")
            for column in HETEROGENEOUS_METRIC_COLUMNS
        })
    return tagged


def run_heterogeneous_experiment(args):
    metrics_path = args.results_dir / "heterogeneous_noise_metrics.csv"
    summary_path = args.results_dir / "heterogeneous_noise_summary.csv"
    history_path = args.results_dir / "heterogeneous_adaptive_mu_history.csv"

    for path in (metrics_path, summary_path, history_path):
        if path.exists():
            path.unlink()

    all_rows = []
    for noise_rate in args.noise_rates:
        for noisy_center in CENTERS:
            for seed in args.seeds:
                print(
                    f"Heterogeneous: seed={seed}, noise_rate={noise_rate:.0%}, "
                    f"noisy_center={noisy_center} ({NAMES[noisy_center]})"
                )
                data = load_heterogeneous_data(seed, noise_rate, noisy_center)

                set_reproducible_seed(seed)
                local_models = run_local_only(
                    data,
                    epochs=LOCAL_EPOCHS,
                    lr=LR,
                    batch_size=BATCH_SIZE,
                    seed=seed,
                )
                rows = tag_heterogeneous_rows(
                    evaluate_models("local_only", local_models, data, seed, noise_rate),
                    noisy_center,
                    noise_rate,
                )

                fedavg_models = run_fedavg(data, seed)
                rows += tag_heterogeneous_rows(
                    evaluate_models("fedavg", fedavg_models, data, seed, noise_rate),
                    noisy_center,
                    noise_rate,
                )

                for mu in (0.01, 0.1, 1.0):
                    personal_weights = run_fixed_personal(data, seed, mu)
                    method = f"personal_fixed_mu_{mu:g}"
                    rows += tag_heterogeneous_rows(
                        evaluate_fixed_personal(
                            method, personal_weights, data, seed, noise_rate, mu
                        ),
                        noisy_center,
                        noise_rate,
                    )

                adaptive_weights, final_mu, mean_mu = run_adaptive_personal(data, seed)
                rows += tag_heterogeneous_rows(
                    evaluate_fixed_personal(
                        "personal_adaptive",
                        adaptive_weights,
                        data,
                        seed,
                        noise_rate,
                        mean_mu,
                    ),
                    noisy_center,
                    noise_rate,
                )

                for center in CENTERS:
                    append_csv(
                        history_path,
                        [{
                            "noise_rate": noise_rate,
                            "noisy_center": noisy_center,
                            "seed": seed,
                            "center": center,
                            "mu": final_mu[center],
                        }],
                        [
                            "noise_rate", "noisy_center", "seed",
                            "center", "mu",
                        ],
                    )

                append_csv(
                    metrics_path,
                    rows,
                    HETEROGENEOUS_METRIC_COLUMNS,
                )
                all_rows.extend(rows)

    summarize_heterogeneous(all_rows, summary_path)
    print(f"Saved heterogeneous seed-level metrics to {metrics_path}")
    print(f"Saved heterogeneous mean/std summary to {summary_path}")
    plot_heterogeneous_noise(summary_path, args.results_dir / "figures")
    plot_heterogeneous_per_hospital(summary_path, args.results_dir / "figures")


def run_uniform_experiment(args):
    metrics_path = args.results_dir / "uniform_noise_metrics.csv"
    summary_path = args.results_dir / "uniform_noise_summary.csv"
    history_path = args.results_dir / "adaptive_mu_history.csv"

    for path in (metrics_path, summary_path, history_path):
        if path.exists():
            path.unlink()

    all_rows = []
    for noise_rate in args.noise_rates:
        for seed in args.seeds:
            print(f"Uniform: seed={seed}, noise_rate={noise_rate:.0%}")
            data = load_noisy_data(seed, noise_rate)

            set_reproducible_seed(seed)
            local_models = run_local_only(
                data,
                epochs=LOCAL_EPOCHS,
                lr=LR,
                batch_size=BATCH_SIZE,
                seed=seed,
            )
            local_rows = evaluate_models(
                "local_only", local_models, data, seed, noise_rate
            )

            fedavg_models = run_fedavg(data, seed)
            fedavg_rows = evaluate_models(
                "fedavg", fedavg_models, data, seed, noise_rate
            )

            rows = local_rows + fedavg_rows

            for mu in (0.01, 0.1, 1.0):
                personal_weights = run_fixed_personal(data, seed, mu)
                method = f"personal_fixed_mu_{mu:g}"
                rows.extend(evaluate_fixed_personal(
                    method, personal_weights, data, seed, noise_rate, mu
                ))

            adaptive_weights, final_mu, mean_mu = run_adaptive_personal(data, seed)
            adaptive_rows = evaluate_fixed_personal(
                "personal_adaptive", adaptive_weights, data, seed, noise_rate, mean_mu
            )
            rows.extend(adaptive_rows)

            for center in CENTERS:
                append_csv(
                    history_path,
                    [{
                        "noise_rate": noise_rate,
                        "seed": seed,
                        "center": center,
                        "mu": final_mu[center],
                    }],
                    ["noise_rate", "seed", "center", "mu"],
                )

            append_csv(metrics_path, rows, METRIC_COLUMNS)
            all_rows.extend(rows)

    summarize(all_rows, summary_path)
    print(f"Saved seed-level metrics to {metrics_path}")
    print(f"Saved mean/std summary to {summary_path}")
    plot_uniform_noise(summary_path, args.results_dir / "figures")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run uniform and heterogeneous label-noise experiments"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--noise-rates", type=float, nargs="+", default=DEFAULT_NOISE_RATES)
    parser.add_argument("--rounds", type=int, default=N_ROUNDS)
    parser.add_argument("--results-dir", type=Path, default=Path("results/noise_experiments"))
    parser.add_argument(
        "--experiment",
        choices=("uniform", "heterogeneous", "both"),
        default="both",
        help="Which experiment to run (default: both)",
    )
    return parser


def main():
    global N_ROUNDS
    args = parse_args().parse_args()
    N_ROUNDS = args.rounds

    if args.experiment in ("uniform", "both"):
        run_uniform_experiment(args)
    if args.experiment in ("heterogeneous", "both"):
        run_heterogeneous_experiment(args)


METHOD_LABELS = {
    "local_only": "Local only",
    "fedavg": "FedAvg",
    "personal_fixed_mu_0.01": "Personal μ=0.01",
    "personal_fixed_mu_0.1": "Personal μ=0.1",
    "personal_fixed_mu_1": "Personal μ=1.0",
    "personal_adaptive": "Adaptive μ",
}


def plot_uniform_noise(summary_path, output_dir):
    """Create aggregate degradation and per-hospital AUROC figures."""
    df = pd.read_csv(summary_path)
    figures_dir = Path(output_dir) / "uniform"
    figures_dir.mkdir(parents=True, exist_ok=True)

    aggregate = df[df["center"] == -1].copy()
    methods = [m for m in METHOD_LABELS if m in set(aggregate["method"])]

    for metric, title, ylabel in (
        ("auroc", "AUROC vs. Uniform Label Noise", "AUROC"),
        ("sensitivity", "Sensitivity vs. Uniform Label Noise", "Sensitivity"),
        ("ece", "ECE vs. Uniform Label Noise", "ECE"),
        ("brier", "Brier Score vs. Uniform Label Noise", "Brier score"),
    ):
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for method in methods:
            part = aggregate[aggregate["method"] == method].sort_values("noise_rate")
            ax.plot(
                part["noise_rate"] * 100,
                part[f"{metric}_mean"],
                marker="o",
                linewidth=2,
                label=METHOD_LABELS[method],
            )
            ax.fill_between(
                part["noise_rate"] * 100,
                part[f"{metric}_mean"] - part[f"{metric}_std"].fillna(0),
                part[f"{metric}_mean"] + part[f"{metric}_std"].fillna(0),
                alpha=0.12,
            )
        ax.set_xlabel("Symmetric label noise")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(sorted(aggregate["noise_rate"].unique() * 100))
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        path = figures_dir / f"uniform_{metric}_vs_noise.png"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    per_center = df[df["center"] != -1].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, center in zip(axes.ravel(), CENTERS):
        part = per_center[per_center["center"] == center]
        for method in methods:
            method_part = part[part["method"] == method].sort_values("noise_rate")
            ax.plot(
                method_part["noise_rate"] * 100,
                method_part["auroc_mean"],
                marker="o",
                linewidth=1.8,
                label=METHOD_LABELS[method],
            )
        ax.set_title(NAMES[center])
        ax.set_xticks(sorted(per_center["noise_rate"].unique() * 100))
        ax.set_xlabel("Label noise")
        ax.set_ylabel("AUROC")
        ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="lower center", frameon=False)
    fig.suptitle("Per-Hospital AUROC Under Uniform Label Noise")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    path = figures_dir / "uniform_auroc_per_hospital.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_heterogeneous_noise(summary_path, output_dir):
    """Create aggregate degradation plots for one noisy hospital at a time."""
    df = pd.read_csv(summary_path)
    aggregate = df[df["center"] == -1].copy()
    figures_dir = Path(output_dir) / "heterogeneous"
    figures_dir.mkdir(parents=True, exist_ok=True)

    methods = [m for m in METHOD_LABELS if m in set(aggregate["method"])]

    for metric, title, ylabel in (
        ("auroc", "AUROC When One Hospital Has Noisy Labels", "AUROC"),
        ("sensitivity", "Sensitivity When One Hospital Has Noisy Labels", "Sensitivity"),
        ("ece", "ECE When One Hospital Has Noisy Labels", "ECE"),
        ("brier", "Brier Score When One Hospital Has Noisy Labels", "Brier score"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        for ax, noisy_center in zip(axes.ravel(), CENTERS):
            part = aggregate[aggregate["noisy_center"] == noisy_center]
            for method in methods:
                method_part = part[part["method"] == method].sort_values("noise_rate")
                ax.plot(
                    method_part["noise_rate"] * 100,
                    method_part[f"{metric}_mean"],
                    marker="o",
                    linewidth=1.8,
                    label=METHOD_LABELS[method],
                )
            ax.set_title(f"Noisy: {NAMES[noisy_center]}")
            ax.set_xticks(sorted(aggregate["noise_rate"].unique() * 100))
            ax.set_xlabel("Label noise")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=3, loc="lower center", frameon=False)
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0.08, 1, 0.96))
        path = figures_dir / f"heterogeneous_{metric}_aggregate.png"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


def plot_heterogeneous_per_hospital(summary_path, output_dir):
    """
    Plot each hospital's individual test metrics when each possible hospital
    is the one receiving noisy training labels.

    For each noisy hospital and metric, create a 2x2 figure. Each subplot is
    the evaluation hospital, and each line is a training method. This makes
    cross-hospital effects visible (for example, Hungary noisy -> Switzerland
    evaluated).
    """
    df = pd.read_csv(summary_path)
    per_hospital = df[df["center"] != -1].copy()

    figures_dir = Path(output_dir) / "heterogeneous" / "per_hospital"
    figures_dir.mkdir(parents=True, exist_ok=True)

    metric_specs = (
        ("auroc", "AUROC", "Higher is better"),
        ("sensitivity", "Sensitivity", "Higher is better"),
        ("ece", "ECE", "Lower is better"),
        ("brier", "Brier score", "Lower is better"),
    )

    methods = [
        method for method in METHOD_LABELS
        if method in set(per_hospital["method"])
    ]

    for noisy_center in CENTERS:
        noisy_name = NAMES[noisy_center].lower().replace(" ", "_")
        noisy_data = per_hospital[
            per_hospital["noisy_center"] == noisy_center
        ]

        for metric, metric_label, direction in metric_specs:
            fig, axes = plt.subplots(
                2, 2, figsize=(13, 9), sharex=True, sharey=True
            )

            for ax, evaluated_center in zip(axes.ravel(), CENTERS):
                center_data = noisy_data[
                    noisy_data["center"] == evaluated_center
                ]

                for method in methods:
                    method_data = center_data[
                        center_data["method"] == method
                    ].sort_values("noise_rate")

                    if method_data.empty:
                        continue

                    x = method_data["noise_rate"].to_numpy() * 100
                    mean = method_data[f"{metric}_mean"].to_numpy()
                    std = method_data[f"{metric}_std"].fillna(0).to_numpy()

                    ax.plot(
                        x,
                        mean,
                        marker="o",
                        linewidth=1.8,
                        label=METHOD_LABELS[method],
                    )
                    ax.fill_between(
                        x,
                        mean - std,
                        mean + std,
                        alpha=0.10,
                    )

                ax.set_title(f"Evaluated hospital: {NAMES[evaluated_center]}")
                ax.set_xlabel("Noise in training labels (%)")
                ax.set_ylabel(metric_label)
                ax.set_xticks(
                    sorted(noisy_data["noise_rate"].unique() * 100)
                )
                ax.grid(alpha=0.25)

            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                ncols=3,
                loc="lower center",
                frameon=False,
            )
            fig.suptitle(
                f"Per-Hospital {metric_label}: "
                f"{NAMES[noisy_center]} Has Noisy Training Labels\n"
                f"{direction}; lines compare training methods",
                y=0.98,
            )
            fig.tight_layout(rect=(0, 0.09, 1, 0.93))

            path = figures_dir / (
                f"heterogeneous_{noisy_name}_{metric}_per_hospital.png"
            )
            fig.savefig(path, dpi=220, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
