from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance
from .joint import evaluate_joint
from .ablation import schedule_ablation


HOURS = [162, 168, 180, 186]

RHO = 1.85

CPU_WEIGHTS = [0.0, 0.2, 0.7]

SEEDS = [42, 43, 44, 45, 46]

METHODS = [
    "random_placement",
    "random_order_joint",
    "cpu_order_joint",
    "joint_greedy"
]

RANDOM_METHODS = {
    "random_placement",
    "random_order_joint"
}

RESULTS = Path("results")


def run():

    RESULTS.mkdir(exist_ok=True)

    records = []

    warmup = load_instance(
        hour=162,
        rho=RHO,
        pressure_model="miss_rate"
    )

    print("Compiling kernels...", flush=True)

    for method in METHODS:

        schedule_ablation(
            warmup,
            weights=[0.2, 0.4, 0.4],
            method=method
        )

    for hour in HOURS:

        instance = load_instance(
            hour=hour,
            rho=RHO,
            pressure_model="miss_rate"
        )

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

            print(
                f"\n===== HOUR {hour} "
                f"| CPU WEIGHT {wc:.2f} =====",
                flush=True
            )

            for method in METHODS:

                seeds = (
                    SEEDS
                    if method in RANDOM_METHODS
                    else [42]
                )

                for seed in seeds:

                    start = perf_counter()

                    assignment = schedule_ablation(
                        instance,
                        weights,
                        method,
                        seed
                    )

                    runtime = (
                        perf_counter() - start
                    )

                    base_record = {
                        "hour": hour,
                        "rho": RHO,
                        "cpu_weight": wc,
                        "method": method,
                        "seed": seed,
                        "runtime_sec": runtime
                    }

                    if np.any(assignment < 0):

                        records.append({
                            **base_record,
                            "feasible": False
                        })

                        print(
                            f"{method:22s} | "
                            f"seed={seed} | FAILED",
                            flush=True
                        )

                        continue

                    metrics = evaluate_joint(
                        instance,
                        assignment,
                        weights
                    )

                    assert metrics["feasible"]

                    pressure_reduction = 100 * (
                        1 - metrics["objective"]
                        / historical["objective"]
                    )

                    joint_reduction = 100 * (
                        1 - metrics["joint_objective"]
                        / historical["joint_objective"]
                    )

                    records.append({
                        **base_record,
                        **metrics,

                        "pressure_reduction_pct":
                            pressure_reduction,

                        "joint_reduction_pct":
                            joint_reduction
                    })

                    np.save(
                        RESULTS / (
                            f"assignment_{hour}_"
                            f"ablation_{method}_"
                            f"{wc:.3f}_{seed}.npy"
                        ),
                        assignment
                    )

                    print(
                        f"{method:22s} | "
                        f"seed={seed} | "
                        f"CPU std="
                        f"{metrics['cpu_std_pct']:.3f} | "
                        f"Pressure reduction="
                        f"{pressure_reduction:.3f}% | "
                        f"Joint gap="
                        f"{metrics['joint_gap_pct']:.3f}% | "
                        f"Time={runtime:.3f}s",
                        flush=True
                    )

        pd.DataFrame(records).to_csv(
            RESULTS / "ablation_experiment.csv",
            index=False
        )

    df = pd.DataFrame(records)

    columns = [
        "cpu_std_pct",
        "cache_std",
        "bw_std",
        "pressure_reduction_pct",
        "joint_reduction_pct",
        "joint_gap_pct",
        "runtime_sec"
    ]

    feasible = df[df["feasible"]]

    # Average seeds within each snapshot first.
    # Then give each snapshot equal weight.
    per_snapshot = (
        feasible.groupby([
            "hour",
            "cpu_weight",
            "method"
        ])[columns]
        .mean()
        .reset_index()
    )

    per_snapshot.to_csv(
        RESULTS / "ablation_per_snapshot.csv",
        index=False
    )

    for wc in CPU_WEIGHTS:

        subset = per_snapshot[
            per_snapshot["cpu_weight"] == wc
        ]

        print(
            f"\n===== CPU WEIGHT {wc:.2f} ====="
        )

        print(
            subset.groupby("method")[columns]
            .mean()
            .round(4)
            .to_string()
        )

    print("\n===== FEASIBILITY =====\n")

    print(
        df.groupby([
            "cpu_weight",
            "method"
        ])["feasible"]
        .agg(["sum", "count", "mean"])
        .to_string()
    )

    print("\n===== RANDOM SEED VARIABILITY =====\n")

    random_runs = feasible[
        feasible["method"].isin(RANDOM_METHODS)
    ]

    print(
        random_runs.groupby([
            "hour",
            "cpu_weight",
            "method"
        ])["joint_gap_pct"]
        .std()
        .groupby([
            "cpu_weight",
            "method"
        ])
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
