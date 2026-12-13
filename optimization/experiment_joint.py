from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance

from .joint import (
    schedule_joint,
    evaluate_joint
)


HOURS = [162, 168, 180, 186]

RHOS = [1.5, 1.85]

CPU_WEIGHTS = [
    0.0,
    0.01,
    0.025,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    1.0
]

RESULTS = Path("results")


def run():

    records = []

    print("Compiling joint kernel...", flush=True)

    warmup = load_instance(
        hour=162,
        rho=1.85,
        pressure_model="miss_rate"
    )

    schedule_joint(
        warmup,
        [0.3, 0.35, 0.35]
    )

    for hour in HOURS:

        instance = load_instance(
            hour=hour,
            rho=1.85,
            pressure_model="miss_rate"
        )

        for rho in RHOS:

            instance.rho = rho

            print(
                f"\n===== HOUR {hour} "
                f"| RHO {rho} =====",
                flush=True
            )

            for wc in CPU_WEIGHTS:

                wq = (1.0 - wc) / 2
                wb = (1.0 - wc) / 2

                weights = np.array([
                    wc, wq, wb
                ])

                historical = evaluate_joint(
                    instance,
                    instance.historical,
                    weights
                )

                start = perf_counter()

                assignment = schedule_joint(
                    instance,
                    weights
                )

                runtime = perf_counter() - start

                if np.any(assignment < 0):

                    print(
                        f"wc={wc:.3f} FAILED",
                        flush=True
                    )

                    records.append({
                        "hour": hour,
                        "rho": rho,
                        "cpu_weight": wc,
                        "feasible": False,
                        "runtime_sec": runtime
                    })

                    continue

                metrics = evaluate_joint(
                    instance,
                    assignment,
                    weights
                )

                pressure_reduction = 100 * (
                    1 - metrics["objective"]
                    / historical["objective"]
                )

                joint_reduction = 100 * (
                    1 - metrics["joint_objective"]
                    / historical["joint_objective"]
                )

                records.append({
                    "hour": hour,
                    "rho": rho,

                    "cpu_weight": wc,
                    "cache_weight": wq,
                    "bw_weight": wb,

                    "runtime_sec": runtime,

                    "pressure_reduction_pct":
                        pressure_reduction,

                    "joint_reduction_pct":
                        joint_reduction,

                    **metrics
                })

                np.save(
                    RESULTS / (
                        f"assignment_{hour}_"
                        f"{rho:.2f}_"
                        f"joint_{wc:.3f}.npy"
                    ),
                    assignment
                )

                print(
                    f"wc={wc:.3f} | "
                    f"CPU std="
                    f"{metrics['cpu_std_pct']:.3f} | "
                    f"Cache std="
                    f"{metrics['cache_std']:.3f} | "
                    f"BW std="
                    f"{metrics['bw_std']:.3f} | "
                    f"Gap="
                    f"{metrics['joint_gap_pct']:.3f}% | "
                    f"Time={runtime:.3f}s",
                    flush=True
                )

            pd.DataFrame(records).to_csv(
                RESULTS / "joint_experiment.csv",
                index=False
            )

    df = pd.DataFrame(records)

    columns = [
        "cpu_std_pct",
        "cache_std",
        "bw_std",
        "pressure_reduction_pct",
        "joint_gap_pct",
        "runtime_sec"
    ]

    print("\n===== FEASIBLE MEAN RESULTS =====\n")

    print(
        df[df["feasible"]]
        .groupby(["rho", "cpu_weight"])[columns]
        .mean()
        .round(4)
        .to_string()
    )

    print("\n===== FEASIBLE COUNTS =====\n")

    print(
        df.groupby(["rho", "cpu_weight"])[
            "feasible"
        ].sum().to_string()
    )


if __name__ == "__main__":
    run()
