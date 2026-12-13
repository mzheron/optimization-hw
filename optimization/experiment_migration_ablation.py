from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance
from .joint import evaluate_joint
from .joint_migration import optimize_joint_migrations


HOURS = [162, 168, 180, 186]

RHO = 1.85

CPU_WEIGHTS = [0.05, 0.20, 0.70]

BUDGET_PCTS = [
    0.0,
    0.1,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    7.5,
    10.0
]

METHODS = [
    "random",
    "cpu",
    "norm",
    "gain"
]

SEEDS = [42, 43, 44, 45, 46]

RESULTS = Path("results")


def run():

    records = []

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
                (1 - wc) / 2,
                (1 - wc) / 2
            ])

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

            reference_gain = (
                historical["joint_objective"]
                - reference["joint_objective"]
            )

            for method in METHODS:

                seeds = (
                    SEEDS
                    if method == "random"
                    else [42]
                )

                for seed in seeds:

                    print(
                        f"\nHour={hour} | "
                        f"CPU weight={wc:.2f} | "
                        f"Method={method} | "
                        f"Seed={seed}",
                        flush=True
                    )

                    start = perf_counter()

                    checkpoints = (
                        optimize_joint_migrations(
                            instance,
                            weights=weights,
                            budgets=budgets,
                            batch_size=256,
                            verbose=False,
                            priority_method=method,
                            seed=seed
                        )
                    )

                    runtime = (
                        perf_counter() - start
                    )

                    for pct, (metrics, assignment) in zip(
                        BUDGET_PCTS,
                        checkpoints
                    ):

                        gain = (
                            historical["joint_objective"]
                            - metrics["joint_objective"]
                        )

                        records.append({
                            "hour": hour,
                            "rho": RHO,
                            "cpu_weight": wc,
                            "method": method,
                            "seed": seed,
                            "budget_pct": pct,

                            "retained_joint_benefit_pct":
                                100 * gain / reference_gain
                                if reference_gain > 0
                                else np.nan,

                            "sweep_runtime_sec":
                                runtime,

                            **metrics
                        })

                        print(
                            f"Budget={pct:5.1f}% | "
                            f"CPU std="
                            f"{metrics['cpu_std_pct']:.3f} | "
                            f"Pressure reduction="
                            f"{metrics['pressure_reduction_pct']:.3f}% | "
                            f"Joint gap="
                            f"{metrics['joint_gap_pct']:.3f}%",
                            flush=True
                        )

                    pd.DataFrame(records).to_csv(
                        RESULTS / "migration_ablation.csv",
                        index=False
                    )

    df = pd.DataFrame(records)

    columns = [
        "migration_pct",
        "cpu_std_pct",
        "pressure_reduction_pct",
        "joint_gap_pct",
        "retained_joint_benefit_pct",
        "sweep_runtime_sec"
    ]

    per_snapshot = (
        df.groupby([
            "hour",
            "cpu_weight",
            "method",
            "budget_pct"
        ])[columns]
        .mean()
        .reset_index()
    )

    per_snapshot.to_csv(
        RESULTS / "migration_ablation_per_snapshot.csv",
        index=False
    )

    for wc in CPU_WEIGHTS:

        subset = per_snapshot[
            per_snapshot["cpu_weight"] == wc
        ]

        print(
            f"\n===== CPU WEIGHT {wc:.2f} ====="
        )

        for metric in [
            "retained_joint_benefit_pct",
            "joint_gap_pct",
            "cpu_std_pct"
        ]:

            print(f"\n{metric}:\n")

            print(
                subset.pivot_table(
                    index="budget_pct",
                    columns="method",
                    values=metric,
                    aggfunc="mean"
                ).round(4).to_string()
            )

    print("\n===== MEAN SWEEP RUNTIMES =====\n")

    print(
        per_snapshot.groupby([
            "cpu_weight",
            "method"
        ])["sweep_runtime_sec"]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
