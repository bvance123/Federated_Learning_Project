"""Figure: how the leash strength mu trades ranking for sensitivity at one hospital.

Reads permanent_results/sweep_metrics.csv (from fl/sweep.py, 30 seeds) and draws,
for one hospital, the mean +/- 1 SD across seeds of AUROC and sensitivity for:
local-only (no leash), personal models at each shared mu, and FedAvg (one shared model).

Owner: Bennett

Run from the repo root:
    python -m eval.plot_mu_dial                 # Long Beach VA (center 3)
    python -m eval.plot_mu_dial --center 0      # any other hospital
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {0: "Cleveland", 1: "Hungary", 2: "Switzerland", 3: "Long Beach VA"}
MU_VALUES = [0.01, 0.1, 1.0, 10.0]

# Colors and inks (validated categorical slots 1-2; text never wears series color)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

SERIES = [
    # column, legend label, color, marker
    ("auroc", "AUROC (how well patients are ranked)", BLUE, "o"),
    ("sensitivity", "Sensitivity (share of sick patients caught)", ORANGE, "s"),
]


def load_points(csv_path, center):
    """Return {metric: (means, sds)} in x order: local-only, each mu, FedAvg."""
    df = pd.read_csv(csv_path)
    df = df[df["center"] == center]
    methods = ["local_only"] + [f"shared_mu_{mu}" for mu in MU_VALUES] + ["fedavg"]

    n_seeds = df.groupby("method")["seed"].nunique()
    for m in methods:
        if m not in n_seeds:
            raise ValueError(f"method {m} missing from {csv_path}")

    stats = df.groupby("method")[["auroc", "sensitivity"]].agg(["mean", "std"])
    points = {}
    for metric, *_ in SERIES:
        means = [stats.loc[m, (metric, "mean")] for m in methods]
        sds = [stats.loc[m, (metric, "std")] for m in methods]
        points[metric] = (means, sds)
    n_test = int(df["n_test"].iloc[0])
    return points, int(n_seeds.min()), n_test


def plot(points, n_seeds, n_test, center, out_path):
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)

    x_local, x_fed = 0, 5
    x_mu = [1, 2, 3, 4]

    for metric, label, color, marker in SERIES:
        means, sds = points[metric]
        mu_means, mu_sds = means[1:-1], sds[1:-1]

        # Personal models: line + wash band (mean +/- 1 SD)
        lo = [m - s for m, s in zip(mu_means, mu_sds)]
        hi = [m + s for m, s in zip(mu_means, mu_sds)]
        ax.fill_between(x_mu, lo, hi, color=color, alpha=0.10, linewidth=0)
        ax.plot(x_mu, mu_means, color=color, linewidth=2, solid_capstyle="round",
                marker=marker, markersize=8, markeredgecolor="white",
                markeredgewidth=2, label=label, zorder=3)

        # Reference methods at both ends: hollow markers with SD whiskers
        for x, i in [(x_local, 0), (x_fed, -1)]:
            ax.errorbar(x, means[i], yerr=sds[i], color=color, linewidth=1.2,
                        capsize=0, zorder=2)
            ax.plot(x, means[i], marker=marker, markersize=9, color="white",
                    markeredgecolor=color, markeredgewidth=2, zorder=3)
            ax.annotate(f"{means[i]:.2f}", (x, means[i]),
                        xytext=(-14 if i == 0 else 14, 0), textcoords="offset points",
                        ha="right" if i == 0 else "left", va="center",
                        fontsize=11, color=INK, fontweight="semibold")

    # Axes and chrome
    ax.set_xticks([x_local] + x_mu + [x_fed])
    ax.set_xticklabels(["Local-only\n(no sharing)", "0.01", "0.1", "1", "10",
                        "FedAvg\n(one shared model)"], fontsize=10.5, color=INK_2)
    ax.axvline(0.5, color=AXIS, linewidth=1)
    ax.axvline(4.5, color=AXIS, linewidth=1)
    ax.set_xlim(-0.75, 5.75)
    ax.set_xlabel("Personal models: leash strength μ  (looser  →  tighter to the shared model)",
                  fontsize=10.5, color=INK_2, labelpad=8)

    ax.set_ylim(0.4, 0.9)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.tick_params(axis="y", labelsize=10.5, colors=INK_2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)

    name = NAMES[center]
    fig.text(0.06, 0.955,
             f"{name}: a tighter leash ranks patients better but misses more sick ones",
             ha="left", va="top", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.06, 0.895,
             f"Mean ± 1 SD over {n_seeds} seeds (seeds vary training; the {n_test}-patient "
             f"test set is fixed). Equal training budget for all methods.",
             ha="left", va="top", fontsize=10, color=INK_2)
    fig.legend(loc="upper left", bbox_to_anchor=(0.05, 0.85), ncol=2, frameon=False,
               fontsize=10.5, labelcolor=INK, handlelength=2.2, columnspacing=2.5)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.77, bottom=0.17)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--center", type=int, default=3, choices=list(NAMES))
    parser.add_argument("--csv", default="permanent_results/sweep_metrics.csv")
    args = parser.parse_args()

    points, n_seeds, n_test = load_points(args.csv, args.center)
    slug = NAMES[args.center].lower().replace(" ", "_")
    out = Path("permanent_results/figures") / f"mu_dial_{slug}.png"
    plot(points, n_seeds, n_test, args.center, out)

    for metric, *_ in SERIES:
        means, _ = points[metric]
        print(metric, " ".join(f"{m:.3f}" for m in means))
    print("saved", out)


if __name__ == "__main__":
    main()
