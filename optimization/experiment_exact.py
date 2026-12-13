from pathlib import Path

import numpy as np
import pandas as pd

from time import perf_counter

from .small_instance import sample_instance
from .exact import solve_exact

from .joint import (
    schedule_joint,
    evaluate_joint
)

from .joint_migration import (
    optimize_joint_migrations,
    build_resources,
    calculate_resource_loads
)


RESULTS = Path("results")

CONFIGURATIONS = [
    (3, 4),
    (3, 6),
    (4, 6)
]

SEEDS = [42, 43, 44]

WEIGHTS = [0.7, 0.15, 0.15]

TIME_LIMIT = 30.0


def migration_lower_bound(
    instance,
    weights,
    budget
):

    resources, fixed = build_resources(
        instance,
        weights
    )

    loads = calculate_resource_loads(
        instance.historical,
        resources,
        fixed
    )

    historical_objective = (
        np.sum(loads ** 2) / instance.m
    )

    if budget is None:

        return 1.0

    upper_gains = (
        2.0 * np.sum(
            resources * (
                loads[instance.historical]
                - resources
            ),
            axis=1
        )
        / instance.m
    )

    upper_gains = np.sort(
        np.maximum(upper_gains, 0.0)
    )[::-1]

    return float(
        max(
            1.0,
            historical_objective
            - upper_gains[:budget].sum()
        )
    )


def run():

    RESULTS.mkdir(exist_ok=True)

    records = []

    for machines, per_machine in CONFIGURATIONS:

        for seed in SEEDS:

            instance = sample_instance(
                hour=162,
                machines=machines,
                workloads_per_machine=per_machine,
                seed=seed
            )

            historical = evaluate_joint(
                instance,
                instance.historical,
                WEIGHTS
            )

            assert historical["feasible"]

            budgets = [
                1,
                max(2, instance.n // 4),
                None
            ]

            for budget in budgets:

                print(
                    f"\nn={instance.n} | "
                    f"m={instance.m} | "
                    f"seed={seed} | "
                    f"budget={budget}",
                    flush=True
                )

                start = perf_counter()

                if budget is None:

                    heuristic_assignment = (
                        schedule_joint(
                            instance,
                            WEIGHTS
                        )
                    )

                    # Greedy construction can fail
                    # on tightly constrained instances.
                    if np.any(
                        heuristic_assignment < 0
                    ):

                        heuristic_assignment = None

                else:

                    checkpoints = (
                        optimize_joint_migrations(
                            instance,
                            WEIGHTS,
                            budgets=[budget],
                            verbose=False
                        )
                    )

                    _, heuristic_assignment = (
                        checkpoints[0]
                    )

                heuristic_runtime = (
                    perf_counter() - start
                )

                if heuristic_assignment is None:

                    heuristic_objective = np.nan

                    warm_start = (
                        instance.historical
                    )

                else:

                    metrics = evaluate_joint(
                        instance,
                        heuristic_assignment,
                        WEIGHTS
                    )

                    heuristic_objective = (
                        metrics["joint_objective"]
                    )

                    warm_start = (
                        heuristic_assignment
                    )

                analytical_lb = (
                    migration_lower_bound(
                        instance,
                        WEIGHTS,
                        budget
                    )
                )

                exact, assignment = solve_exact(
                    instance,
                    WEIGHTS,
                    budget=budget,
                    time_limit=TIME_LIMIT,
                    initial_assignment=warm_start
                )

                solver_objective = exact.get(
                    "joint_objective",
                    np.nan
                )

                if exact["has_solution"]:

                    assert (
                        analytical_lb
                        <= solver_objective + 1e-5
                    )

                certified_gap = 100 * (
                    heuristic_objective
                    / analytical_lb - 1
                )

                # Only report an actual optimality
                # gap if optimality was established.
                if exact["proven_optimal"]:

                    true_gap = 100 * (
                        heuristic_objective
                        / solver_objective - 1
                    )

                    bound_gap = 100 * (
                        solver_objective
                        / analytical_lb - 1
                    )

                else:

                    true_gap = np.nan
                    bound_gap = np.nan

                combined_lb = max(
                    analytical_lb,
                    exact["dual_bound"]
                )

                combined_gap = 100 * (
                    heuristic_objective
                    / combined_lb - 1
                )

                record = {
                    **exact,

                    "n": instance.n,
                    "m": instance.m,
                    "seed": seed,

                    "budget": (
                        "unrestricted"
                        if budget is None
                        else str(budget)
                    ),

                    "historical_objective":
                        historical["joint_objective"],

                    "heuristic_objective":
                        heuristic_objective,

                    "heuristic_runtime_sec":
                        heuristic_runtime,

                    "analytical_lb":
                        analytical_lb,

                    "certified_gap_pct":
                        certified_gap,

                    "true_gap_pct":
                        true_gap,

                    "bound_gap_pct":
                        bound_gap,

                    "combined_gap_pct":
                        combined_gap
                }
                records.append(record)

                print(
                    f"Status={exact['status']} | "
                    f"Heuristic="
                    f"{heuristic_objective:.6f} | "
                    f"Solver="
                    f"{solver_objective:.6f} | "
                    f"LB={analytical_lb:.6f} | "
                    f"True gap={true_gap:.4f}% | "
                    f"Certified gap="
                    f"{certified_gap:.4f}% | "
                    f"Runtime="
                    f"{exact['runtime_sec']:.3f}s",
                    flush=True
                )

                pd.DataFrame(records).to_csv(
                    RESULTS / "exact_experiment.csv",
                    index=False
                )

    df = pd.DataFrame(records)

    print("\n===== SOLVER STATUS =====\n")

    print(
        df.groupby([
            "n", "m", "budget", "status"
        ]).size().to_string()
    )

    print("\n===== EXACT COMPARISON =====\n")

    columns = [
        "true_gap_pct",
        "certified_gap_pct",
        "bound_gap_pct",
        "combined_gap_pct",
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

    print("\n===== OPTIMALITY COUNTS =====\n")

    print(
        df.groupby([
            "n", "m", "budget"
        ])["proven_optimal"]
        .agg(["sum", "count"])
        .to_string()
    )


if __name__ == "__main__":
    run()
