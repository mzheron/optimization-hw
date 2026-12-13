from pathlib import Path

import pandas as pd


RESULTS = Path("results")

df = pd.read_csv(
    RESULTS / "initial_experiment.csv"
)

workload_counts = {
    162: 60696,
    168: 60665,
    180: 61000,
    186: 60857
}

df["workloads"] = df["hour"].map(
    workload_counts
)

df["migration_pct"] = (
    100 * df["migrations"]
    / df["workloads"]
)

df = df[df["feasible"]].copy()

columns = [
    "migrations",
    "migration_pct",
    "improvement_pct",
    "bound_gap_pct"
]

print("\n===== MIGRATION ANALYSIS =====\n")

print(
    df.groupby(["rho", "algorithm"])[columns]
    .mean()
    .round(4)
    .to_string()
)

print("\n===== MULTI-RESOURCE PER SNAPSHOT =====\n")

print(
    df[df["algorithm"] == "multi_resource"][
        [
            "hour",
            "rho",
            "workloads",
            "migrations",
            "migration_pct",
            "improvement_pct"
        ]
    ]
    .round(4)
    .to_string(index=False)
)
