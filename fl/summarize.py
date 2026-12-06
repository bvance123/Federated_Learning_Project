import pandas as pd

# Both files hold test-set scores, one row per method, hospital and seed
files = ["results/sweep_metrics.csv", "results/personal_loss_metrics.csv"]

frames = []
for f in files:
    frames.append(pd.read_csv(f))
df = pd.concat(frames)

# Local-only appears in both files with identical rows, so keep one copy
df = df.drop_duplicates(subset=["method", "center", "seed"])

names = {0: "Cleveland", 1: "Hungary", 2: "Switzerland", 3: "Long Beach VA"}
df["hospital"] = df["center"].map(names)

# Mean and standard deviation across seeds
summary = df.groupby(["hospital", "method"])[["auroc", "sensitivity", "ece", "brier"]].agg(["mean", "std"]).round(3)

print(summary.to_string())
summary.to_csv("results/summary.csv")