from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance
from .joint import evaluate_joint
from .joint_migration import optimize_joint_migrations


HOURS = [162, 168, 180, 186]

RHO = 1.85

CPU_WEIGHTS = [
    0.05,
    0.20,
    0.70
]

BUDGET_PCTS = [
    0.0,
    0.1,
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


def run():

    records = []

    print("Compiling migration kernel...", flush=True)

    warmup = load_instance(
        hour=162,
        rho=RHO,
        pressure_model="miss_rate"
    )

    optimize_joint_migrations(
        warmup,
        weights=[0.2, 0.4, 0.4],
        budgets=[1],
        verbose=False
    )

    for hour in HOURS:

        instance = load_instance(
            hour=hour,
            rho=RHO,
            pressure_model="miss_rate"
        )

        budgets = [
            int(np.floor(
                pct * instance.n / 100
            ))
            for pct in BUDGET_PCTS
        ]

        for wc in CPU_WEIGHTS:

            weights = np.array([
                wc,
                (1.0 - wc) / 2,
                (1.0 - wc) / 2
            ])

            print(
                f"\n===== HOUR {hour} "
                f"| CPU WEIGHT {wc:.2f} =====",
                flush=True
            )

            historical = evaluate_joint(
                instance,
                instance.historical,
                weights
            )

            reference_assignment = np.load(
                RESULTS / (
                    f"assignment_{hour}_"
                    f"{RHO:.2f}_"
                    f"joint_{wc:.3f}.npy"
                )
            )

            reference = evaluate_joint(
                instance,
                reference_assignment,
                weights
            )

            assert reference["feasible"]

            reference_joint_gain = (
                historical["joint_objective"]
                - reference["joint_objective"]
            )

            reference_pressure_gain = (
                historical["objective"]
                - reference["objective"]
            )

            start = perf_counter()

            checkpoints = optimize_joint_migrations(
                instance,
                weights=weights,
                budgets=budgets,
                batch_size=256
            )

            runtime = perf_counter() - start

            for pct, (metrics, assignment) in zip(
                BUDGET_PCTS,
                checkpoints
            ):

                joint_gain = (
                    historical["joint_objective"]
                    - metrics["joint_objective"]
                )

                pressure_gain = (
                    historical["objective"]
                    - metrics["objective"]
                )

                records.append({
                    "hour": hour,
                    "rho": RHO,
                    "cpu_weight": wc,
                    "requested_budget_pct": pct,

                    "retained_joint_benefit_pct":
                        100 * joint_gain
                        / reference_joint_gain
                        if reference_joint_gain > 0
                        else np.nan,

                    "retained_pressure_benefit_pct":
                        100 * pressure_gain
                        / reference_pressure_gain
                        if reference_pressure_gain > 0
                        else np.nan,

                    "sweep_runtime_sec": runtime,

                    **metrics
                })

                np.save(
                    RESULTS / (
                        f"assignment_{hour}_"
                        f"{RHO:.2f}_"
                        f"joint_migration_"
                        f"{wc:.3f}_{pct:.2f}.npy"
                    ),
                    assignment
                )

            pd.DataFrame(records).to_csv(
                RESULTS / "joint_migration.csv",
                index=False
            )

            print(
                f"Sweep runtime: {runtime:.3f}s",
                flush=True
            )

    df = pd.DataFrame(records)

    columns = [
        "migration_pct",
        "cpu_std_pct",
        "cache_std",
        "bw_std",
        "pressure_reduction_pct",
        "retained_joint_benefit_pct",
        "joint_gap_pct"
    ]

    for wc in CPU_WEIGHTS:

        subset = df[
            df["cpu_weight"] == wc
        ]

        print(
            f"\n===== CPU WEIGHT {wc:.2f} =====\n"
        )

        print(
            subset.groupby(
                "requested_budget_pct"
            )[columns]
            .mean()
            .round(4)
            .to_string()
        )


if __name__ == "__main__":
    run()
