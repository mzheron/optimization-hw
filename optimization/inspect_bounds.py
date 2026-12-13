from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import load_instance
from .objective import (
    objective,
    lower_bound,
    strong_lower_bound
)


RESULTS = Path("results")

HOURS = [162, 168, 180, 186]

ALPHA = 0.5
RHO = 1.85

records = []


for hour in HOURS:

    instance = load_instance(
        hour=hour,
        rho=RHO,
        pressure_model="miss_rate"
    )

    assignment = np.load(
        RESULTS / (
            f"assignment_{hour}_"
            f"{RHO:.2f}_multi_resource.npy"
        )
    )

    j = objective(
        instance,
        assignment,
        ALPHA
    )

    lb_old = lower_bound(
        instance,
        ALPHA
    )

    strong = strong_lower_bound(
        instance,
        ALPHA
    )

    lb_new = strong["bound"]

    assert lb_new >= lb_old - 1e-6
    assert j >= lb_new - 1e-6

    record = {
        "hour": hour,
        "objective": j,
        "old_bound": lb_old,
        "new_bound": lb_new,

        "old_gap_pct": 100 * (
            j / lb_old - 1
        ),

        "new_gap_pct": 100 * (
            j / lb_new - 1
        ),

        "bound_improvement_pct": 100 * (
            lb_new / lb_old - 1
        ),

        "heavy_cache": strong["heavy_cache"],
        "heavy_bw": strong["heavy_bw"]
    }

    records.append(record)


df = pd.DataFrame(records)

print("\n===== LOWER BOUND COMPARISON =====\n")

print(
    df.round(4).to_string(index=False)
)

print("\n===== MEAN RESULTS =====\n")

print(
    df.drop(columns="hour")
    .mean()
    .round(4)
    .to_string()
)

df.to_csv(
    RESULTS / "lower_bound_comparison.csv",
    index=False
)
