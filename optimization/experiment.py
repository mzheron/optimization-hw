from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance
from .objective import evaluate
from .schedulers import schedule


HOURS = [162, 168, 180, 186]

RHOS = [1.5, 1.85]

ALGORITHMS = [
    "ffd",
    "bfd",
    "cpu_balance",
    "cache_aware",
    "multi_resource"
]

ALPHA = 0.5
PRESSURE_MODEL = "miss_rate"

RESULTS = (
    Path(__file__).resolve().parents[1]
    / "results"
)

RESULTS.mkdir(exist_ok=True)

records = []


def run_experiment():

    # Warm up Numba before measuring runtime.
    print("Compiling scheduling kernel...", flush=True)

    warmup = load_instance(
        hour=162,
        rho=1.85,
        pressure_model=PRESSURE_MODEL
    )

    schedule(warmup, "ffd")

    print("Compilation complete.", flush=True)

    for hour in HOURS:

        instance = load_instance(
            hour=hour,
            rho=RHOS[0],
            pressure_model=PRESSURE_MODEL
        )

        for rho in RHOS:

            instance.rho = rho

            print(
                f"\n===== HOUR {hour} | "
                f"RHO {rho:.2f} =====",
                flush=True
            )

            historical = evaluate(
                instance,
                instance.historical,
                ALPHA
            )

            historical_objective = historical["objective"]

            for algorithm in ["historical"] + ALGORITHMS:

                start = perf_counter()

                if algorithm == "historical":
                    assignment = instance.historical.copy()

                else:
                    assignment = schedule(
                        instance,
                        algorithm,
                        ALPHA
                    )

                runtime = perf_counter() - start

                unassigned = int(
                    np.count_nonzero(assignment < 0)
                )

                record = {
                    "hour": hour,
                    "rho": rho,
                    "algorithm": algorithm,
                    "alpha": ALPHA,
                    "pressure_model": PRESSURE_MODEL,
                    "runtime_sec": runtime,
                    "unassigned": unassigned
                }

                if unassigned > 0:

                    record["feasible"] = False
                    record["status"] = "greedy_failed"

                    records.append(record)

                    print(
                        f"{algorithm:16s} "
                        f"FAILED | "
                        f"unassigned={unassigned}",
                        flush=True
                    )

                    continue

                metrics = evaluate(
                    instance,
                    assignment,
                    ALPHA
                )

                improvement = 100.0 * (
                    1.0
                    - metrics["objective"]
                    / historical_objective
                )

                record.update(metrics)

                record["improvement_pct"] = improvement

                record["status"] = (
                    "success"
                    if metrics["feasible"]
                    else "capacity_violation"
                )

                records.append(record)

                np.save(
                    RESULTS / (
                        f"assignment_{hour}_"
                        f"{rho:.2f}_{algorithm}.npy"
                    ),
                    assignment
                )

                print(
                    f"{algorithm:16s} "
                    f"J={metrics['objective']:12.2f} | "
                    f"LB gap={metrics['bound_gap_pct']:7.2f}% | "
                    f"reduction={improvement:7.2f}% | "
                    f"feasible={metrics['feasible']} | "
                    f"time={runtime:.3f}s",
                    flush=True
                )

            # Save incrementally.
            pd.DataFrame(records).to_csv(
                RESULTS / "initial_experiment.csv",
                index=False
            )

    df = pd.DataFrame(records)

    print("\n===== FEASIBLE SOLUTIONS =====")

    columns = [
        "objective",
        "bound_gap_pct",
        "improvement_pct",
        "cpu_std_pct",
        "cache_std",
        "bw_std",
        "runtime_sec"
    ]

    print(
        df[df["feasible"]]
        .groupby(["rho", "algorithm"])[columns]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run_experiment()
