from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS = Path("results")

df = pd.read_csv(
    RESULTS / "migration_experiment.csv"
)

mean = (
    df.groupby("requested_budget_pct")
    .mean(numeric_only=True)
    .reset_index()
)

fig, ax = plt.subplots(figsize=(9, 5))

for hour, group in df.groupby("hour"):

    ax.plot(
        group["migration_pct"],
        group["retained_benefit_pct"],
        alpha=0.35,
        linewidth=1,
        label=f"Hour {hour}"
    )

ax.plot(
    mean["migration_pct"],
    mean["retained_benefit_pct"],
    marker="o",
    linewidth=2.5,
    label="Mean"
)

ax.axhline(
    90,
    linestyle="--",
    label="90% retained benefit"
)

ax.axhline(
    100,
    linestyle=":",
    label="Unrestricted greedy benchmark"
)

ax.set_xlabel("Actual migrated workloads (%)")
ax.set_ylabel("Retained optimization benefit (%)")

ax.set_title(
    "Migration Budget vs. Resource-Pressure Improvement"
)

ax.set_xscale(
    "symlog",
    linthresh=0.1
)

ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS / "migration_tradeoff.pdf",
    bbox_inches="tight"
)

fig.savefig(
    RESULTS / "migration_tradeoff.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
