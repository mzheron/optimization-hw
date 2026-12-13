from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import load_instance

from .experiment_future import (
    load_future_profile,
    evaluate_pressure
)

from .objective import dimension_lower_bound


RESULTS = Path("results")

HOURS = [162, 168, 180, 186]

RHO = 1.85
ALPHA = 0.5

BUDGETS = [
    0.0,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
    50.0,
    100.0
]

records = []


for hour in HOURS:

    instance = load_instance(
        hour=hour,
        rho=RHO,
        pressure_model="miss_rate"
    )

    valid, future_cache, future_bw = (
        load_future_profile(instance)
    )

    past_cache = instance.cache[valid]
    past_bw = instance.bandwidth[valid]

    def past_metrics(assignment):

        return evaluate_pressure(
            assignment[valid],
            past_cache,
            past_bw,
            instance.m,
            ALPHA
        )

    def future_metrics(assignment):

        return evaluate_pressure(
            assignment[valid],
            future_cache,
            future_bw,
            instance.m,
            ALPHA
        )

    historical_past = past_metrics(
        instance.historical
    )

    historical_future = future_metrics(
        instance.historical
    )

    greedy_assignment = np.load(
        RESULTS / (
            f"assignment_{hour}_"
            f"{RHO:.2f}_multi_resource.npy"
        )
    )

    greedy_future = future_metrics(
        greedy_assignment
    )

    greedy_future_gain = (
        historical_future["objective"]
        - greedy_future["objective"]
    )

    q_bound, _ = dimension_lower_bound(
        future_cache,
        instance.m
    )

    b_bound, _ = dimension_lower_bound(
        future_bw,
        instance.m
    )

    future_bound = (
        ALPHA * q_bound
        + (1 - ALPHA) * b_bound
    )

    for budget in BUDGETS:

        assignment = np.load(
            RESULTS / (
                f"assignment_{hour}_"
                f"{RHO:.2f}_"
                f"migration_{budget:.2f}.npy"
            )
        )

        assert assignment.shape == (
            instance.n,
        )

        assert np.all(assignment >= 0)
        assert np.all(assignment < instance.m)

        past = past_metrics(assignment)
        future = future_metrics(assignment)

        past_reduction = 100 * (
            1 - past["objective"]
            / historical_past["objective"]
        )

        future_reduction = 100 * (
            1 - future["objective"]
            / historical_future["objective"]
        )

        retained_future = (
            100 * (
                historical_future["objective"]
                - future["objective"]
            ) / greedy_future_gain
            if greedy_future_gain > 0
            else np.nan
        )

        migrations = np.count_nonzero(
            assignment != instance.historical
        )

        records.append({
            "hour": hour,
            "budget_pct": budget,
            "migration_pct":
                100 * migrations / instance.n,

            "coverage": valid.mean(),

            "past_reduction_pct":
                past_reduction,

            "future_reduction_pct":
                future_reduction,

            "reduction_loss_pp":
                past_reduction
                - future_reduction,

            "retained_future_benefit_pct":
                retained_future,

            "future_bound_gap_pct":
                100 * (
                    future["objective"]
                    / future_bound - 1
                ),

            "future_cache_std":
                future["cache_std"],

            "future_bw_std":
                future["bw_std"]
        })


df = pd.DataFrame(records)

df.to_csv(
    RESULTS / "migration_future.csv",
    index=False
)

columns = [
    "migration_pct",
    "past_reduction_pct",
    "future_reduction_pct",
    "reduction_loss_pp",
    "retained_future_benefit_pct",
    "future_bound_gap_pct"
]

print("\n===== FUTURE MIGRATION RESULTS =====\n")

print(
    df.groupby("budget_pct")[columns]
    .mean()
    .round(4)
    .to_string()
)
