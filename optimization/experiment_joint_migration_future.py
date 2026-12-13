from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import load_instance

from .experiment_future import (
    load_future_profile,
    evaluate_pressure
)

from .objective import dimension_lower_bound
from .joint import resource_bounds


HOURS = [162, 168, 180, 186]

RHO = 1.85

CPU_WEIGHTS = [0.05, 0.20, 0.70]

BUDGETS = [
    0.0, 0.1, 0.5, 1.0, 2.0,
    3.0, 5.0, 7.5, 10.0, 15.0,
    20.0, 30.0, 50.0, 100.0
]

RESULTS = Path("results")


def evaluate_replay(
    instance,
    assignment,
    valid,
    cache,
    bandwidth,
    weights,
    bounds
):

    assert assignment.shape == (instance.n,)
    assert np.all(assignment >= 0)
    assert np.all(assignment < instance.m)

    # Retain all snapshot CPU requests,
    # including workloads without future counters.
    cpu_load = (
        instance.fixed_cpu
        + np.bincount(
            assignment,
            weights=instance.cpu,
            minlength=instance.m
        )
    )

    assert np.all(
        cpu_load <= RHO * instance.capacity + 1e-8
    )

    cpu_fraction = cpu_load / instance.capacity

    q_load = np.bincount(
        assignment[valid],
        weights=cache,
        minlength=instance.m
    )

    b_load = np.bincount(
        assignment[valid],
        weights=bandwidth,
        minlength=instance.m
    )

    components = np.array([
        np.dot(cpu_fraction, cpu_fraction),
        np.dot(q_load, q_load),
        np.dot(b_load, b_load)
    ])

    joint = float(
        np.dot(weights, components / bounds)
    )

    pressure = float(
        0.5 * components[1]
        + 0.5 * components[2]
    )

    return {
        "joint": joint,
        "pressure": pressure,
        "cpu_std_pct": 100 * cpu_fraction.std(),
        "cache_std": q_load.std(),
        "bw_std": b_load.std()
    }


def reduction(value, reference):

    if reference <= 0:
        return np.nan

    return 100 * (1 - value / reference)


def retained(value, historical, reference):

    gain = historical - reference

    if gain <= 0:
        return np.nan

    return 100 * (historical - value) / gain


def run():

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

        # Use identical historical normalization
        # for past and future replay objectives.
        bounds = resource_bounds(instance)

        bounds[1], _ = dimension_lower_bound(
            past_cache,
            instance.m
        )

        bounds[2], _ = dimension_lower_bound(
            past_bw,
            instance.m
        )

        assert np.all(bounds > 0)

        # Future-specific lower bound, expressed
        # using historical normalization.
        future_bounds = bounds.copy()

        future_bounds[1], _ = dimension_lower_bound(
            future_cache,
            instance.m
        )

        future_bounds[2], _ = dimension_lower_bound(
            future_bw,
            instance.m
        )

        for wc in CPU_WEIGHTS:

            weights = np.array([
                wc,
                (1 - wc) / 2,
                (1 - wc) / 2
            ])

            future_joint_lb = float(
                np.dot(
                    weights,
                    future_bounds / bounds
                )
            )

            def past(assignment):

                return evaluate_replay(
                    instance,
                    assignment,
                    valid,
                    past_cache,
                    past_bw,
                    weights,
                    bounds
                )

            def future(assignment):

                return evaluate_replay(
                    instance,
                    assignment,
                    valid,
                    future_cache,
                    future_bw,
                    weights,
                    bounds
                )

            historical_past = past(
                instance.historical
            )

            historical_future = future(
                instance.historical
            )

            reference_assignment = np.load(
                RESULTS / (
                    f"assignment_{hour}_"
                    f"{RHO:.2f}_"
                    f"joint_{wc:.3f}.npy"
                )
            )

            reference_future = future(
                reference_assignment
            )

            for budget in BUDGETS:

                assignment = np.load(
                    RESULTS / (
                        f"assignment_{hour}_"
                        f"{RHO:.2f}_"
                        f"joint_migration_"
                        f"{wc:.3f}_{budget:.2f}.npy"
                    )
                )

                p = past(assignment)
                f = future(assignment)

                migrations = np.count_nonzero(
                    assignment != instance.historical
                )

                assert migrations <= int(
                    np.floor(
                        budget * instance.n / 100
                    )
                )

                assert (
                    f["joint"]
                    >= future_joint_lb - 1e-8
                )

                past_pressure_reduction = reduction(
                    p["pressure"],
                    historical_past["pressure"]
                )

                future_pressure_reduction = reduction(
                    f["pressure"],
                    historical_future["pressure"]
                )

                records.append({
                    "hour": hour,
                    "rho": RHO,
                    "cpu_weight": wc,
                    "budget_pct": budget,

                    "coverage": valid.mean(),

                    "migration_pct":
                        100 * migrations / instance.n,

                    "cpu_std_pct":
                        f["cpu_std_pct"],

                    "past_pressure_reduction_pct":
                        past_pressure_reduction,

                    "future_pressure_reduction_pct":
                        future_pressure_reduction,

                    "pressure_loss_pp":
                        past_pressure_reduction
                        - future_pressure_reduction,

                    "future_joint_reduction_pct":
                        reduction(
                            f["joint"],
                            historical_future["joint"]
                        ),

                    "retained_future_joint_pct":
                        retained(
                            f["joint"],
                            historical_future["joint"],
                            reference_future["joint"]
                        ),

                    "retained_future_pressure_pct":
                        retained(
                            f["pressure"],
                            historical_future["pressure"],
                            reference_future["pressure"]
                        ),

                    "future_joint_gap_pct":
                        100 * (
                            f["joint"]
                            / future_joint_lb - 1
                        ),

                    "future_cache_std":
                        f["cache_std"],

                    "future_bw_std":
                        f["bw_std"]
                })

            print(
                f"Completed hour={hour}, "
                f"CPU weight={wc:.2f}",
                flush=True
            )

    df = pd.DataFrame(records)

    df.to_csv(
        RESULTS / "joint_migration_future.csv",
        index=False
    )

    columns = [
        "migration_pct",
        "cpu_std_pct",
        "future_pressure_reduction_pct",
        "pressure_loss_pp",
        "future_joint_reduction_pct",
        "retained_future_joint_pct",
        "future_joint_gap_pct"
    ]

    for wc in CPU_WEIGHTS:

        subset = df[df["cpu_weight"] == wc]

        print(
            f"\n===== CPU WEIGHT {wc:.2f} =====\n"
        )

        print(
            subset.groupby("budget_pct")[columns]
            .mean()
            .round(4)
            .to_string()
        )

    print("\n===== EVALUATION COUNTS =====\n")

    print(
        df.groupby(
            ["cpu_weight", "budget_pct"]
        ).size().to_string()
    )


if __name__ == "__main__":
    run()
