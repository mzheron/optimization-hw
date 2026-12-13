from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance
from .objective import evaluate, strong_lower_bound
from .migration import optimize_migrations


HOURS = [162, 168, 180, 186]

RHO = 1.85
ALPHA = 0.5

BUDGET_PCTS = [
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

RESULTS = Path("results")

records = []


def run():

    print("Compiling migration kernel...", flush=True)

    warmup = load_instance(
        hour=162,
        rho=RHO,
        pressure_model="miss_rate"
    )

    optimize_migrations(
        warmup,
        budgets=[1],
        verbose=False
    )

    for hour in HOURS:

        print(
            f"\n===== HOUR {hour} =====",
            flush=True
        )

        instance = load_instance(
            hour=hour,
            rho=RHO,
            pressure_model="miss_rate"
        )

        historical = evaluate(
            instance,
            instance.historical,
            ALPHA
        )

        greedy_assignment = np.load(
            RESULTS / (
                f"assignment_{hour}_"
                f"{RHO:.2f}_multi_resource.npy"
            )
        )

        greedy = evaluate(
            instance,
            greedy_assignment,
            ALPHA
        )

        greedy_gain = (
            historical["objective"]
            - greedy["objective"]
        )

        bound = strong_lower_bound(
            instance,
            ALPHA
        )["bound"]

        budgets = [
            int(np.floor(pct * instance.n / 100))
            for pct in BUDGET_PCTS
        ]

        start = perf_counter()

        checkpoints = optimize_migrations(
            instance,
            budgets=budgets,
            alpha=ALPHA,
            batch_size=256
        )

        runtime = perf_counter() - start

        for pct, (metrics, assignment) in zip(
            BUDGET_PCTS,
            checkpoints
        ):

            gain = (
                historical["objective"]
                - metrics["objective"]
            )

            retained = (
                100.0 * gain / greedy_gain
                if greedy_gain > 0
                else np.nan
            )

            record = {
                "hour": hour,
                "rho": RHO,
                "requested_budget_pct": pct,
                "retained_benefit_pct": retained,
                "strong_gap_pct": 100.0 * (
                    metrics["objective"] / bound - 1
                ),
                "sweep_runtime_sec": runtime,
                **metrics
            }

            records.append(record)

            np.save(
                RESULTS / (
                    f"assignment_{hour}_"
                    f"{RHO:.2f}_"
                    f"migration_{pct:.2f}.npy"
                ),
                assignment
            )

        pd.DataFrame(records).to_csv(
            RESULTS / "migration_experiment.csv",
            index=False
        )

        print(
            f"Total sweep runtime: {runtime:.3f}s",
            flush=True
        )

    df = pd.DataFrame(records)

    columns = [
        "migrations",
        "migration_pct",
        "improvement_pct",
        "retained_benefit_pct",
        "strong_gap_pct",
        "cpu_std_pct",
        "cache_std",
        "bw_std"
    ]

    print("\n===== MEAN RESULTS =====\n")

    print(
        df.groupby("requested_budget_pct")[columns]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
