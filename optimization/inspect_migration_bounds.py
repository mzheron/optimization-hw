from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import load_instance
from .objective import migration_bound_curve


RESULTS = Path("results")

HOURS = [162, 168, 180, 186]

RHO = 1.85
ALPHA = 0.5


df = pd.read_csv(
    RESULTS / "migration_experiment.csv"
)

records = []


for hour in HOURS:

    instance = load_instance(
        hour=hour,
        rho=RHO,
        pressure_model="miss_rate"
    )

    bounds = migration_bound_curve(
        instance,
        ALPHA
    )

    group = df[df["hour"] == hour]

    for _, row in group.iterrows():

        budget = int(row["budget"])

        j = float(row["objective"])

        bound = bounds[budget]

        assert j >= bound - 1e-5

        gap = 100 * (
            j / bound - 1
        )

        records.append({
            "hour": hour,
            "requested_budget_pct":
                row["requested_budget_pct"],

            "objective": j,

            "budget_bound": bound,

            "unrestricted_gap_pct":
                row["strong_gap_pct"],

            "budget_gap_pct": gap
        })


result = pd.DataFrame(records)

result.to_csv(
    RESULTS / "migration_bound_comparison.csv",
    index=False
)

print("\n===== MEAN RESULTS =====\n")

print(
    result.groupby("requested_budget_pct")[
        [
            "objective",
            "budget_bound",
            "unrestricted_gap_pct",
            "budget_gap_pct"
        ]
    ]
    .mean()
    .round(4)
    .to_string()
)
