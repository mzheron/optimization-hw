import numpy as np
import pandas as pd


df = pd.read_csv("results/exact_experiment.csv")

print("Rows:", len(df))
print("Columns:", df.columns.tolist())

h = df["heuristic_objective"]
s = df["joint_objective"]
lb = df["analytical_lb"]

# Recompute all gaps independently.
df["verified_true_gap"] = 100 * (h / s - 1)

df["verified_certified_gap"] = 100 * (h / lb - 1)

df["verified_bound_gap"] = 100 * (s / lb - 1)

# Verify the mathematical identity.
lhs = 1 + df["verified_certified_gap"] / 100

rhs = (
    (1 + df["verified_true_gap"] / 100)
    * (1 + df["verified_bound_gap"] / 100)
)

print("\n===== CORRECTNESS CHECKS =====\n")

checks = {
    "Lower bound <= optimum":
        lb <= s + 1e-5,

    "Optimum <= heuristic":
        s <= h + 1e-5,

    "Gap identity":
        np.isclose(lhs, rhs, atol=1e-8),

    "True gap <= certified gap":
        df["verified_true_gap"]
        <= df["verified_certified_gap"] + 1e-5,

    "Bound gap <= certified gap":
        df["verified_bound_gap"]
        <= df["verified_certified_gap"] + 1e-5
}

for name, passed in checks.items():

    print(
        f"{name:32s}: "
        f"{np.sum(passed)}/{len(df)}"
    )

print("\n===== ORIGINAL VS VERIFIED =====\n")

for original, verified in [
    ("true_gap_pct", "verified_true_gap"),
    ("certified_gap_pct", "verified_certified_gap"),
    ("bound_gap_pct", "verified_bound_gap")
]:

    difference = np.abs(
        df[original] - df[verified]
    )

    print(
        f"{original:25s} | "
        f"Maximum discrepancy: "
        f"{difference.max():.8f}"
    )

print("\n===== VERIFIED EXACT RESULTS =====\n")

columns = [
    "verified_true_gap",
    "verified_certified_gap",
    "verified_bound_gap",
    "heuristic_runtime_sec",
    "runtime_sec"
]

print(
    df.groupby([
        "n", "m", "budget"
    ])[columns]
    .mean()
    .round(6)
    .to_string()
)

print("\n===== OVERALL RESULTS =====\n")

print(
    df[columns]
    .agg(["mean", "min", "max"])
    .round(6)
    .to_string()
)

print("\n===== INDIVIDUAL OBJECTIVES =====\n")

print(
    df[[
        "n",
        "m",
        "seed",
        "budget",
        "heuristic_objective",
        "joint_objective",
        "analytical_lb",
        "bound_gap_pct",
        "verified_bound_gap"
    ]].round(6).to_string(index=False)
)

df.to_csv(
    "results/exact_verified.csv",
    index=False
)
