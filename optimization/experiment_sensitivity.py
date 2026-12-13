from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance
from .joint import schedule_joint, evaluate_joint
from .objective import evaluate, strong_lower_bound


HOURS = [162, 168, 180, 186]

RHO = 1.85

MODELS = [
    "raw",
    "weighted",
    "miss_rate"
]

CPU_WEIGHTS = [
    0.0,
    0.05,
    0.2,
    0.7
]

RESULTS = Path("results")


def run():

    records = []

    for hour in HOURS:

        print(
            f"\n===== HOUR {hour} =====",
            flush=True
        )

        instances = {
            model: load_instance(
                hour=hour,
                rho=RHO,
                pressure_model=model
            )
            for model in MODELS
        }

        reference = instances["miss_rate"]

        # All pressure definitions must use
        # identical workloads and host ordering.
        for instance in instances.values():

            assert np.array_equal(
                instance.workload_ids,
                reference.workload_ids
            )

            assert np.array_equal(
                instance.machine_ids,
                reference.machine_ids
            )

            assert np.array_equal(
                instance.cpu,
                reference.cpu
            )

            assert np.array_equal(
                instance.fixed_cpu,
                reference.fixed_cpu
            )

        historical = {
            model: evaluate(
                instance,
                instance.historical,
                alpha=0.5
            )
            for model, instance
            in instances.items()
        }

        bounds = {
            model: strong_lower_bound(
                instance,
                alpha=0.5
            )["bound"]
            for model, instance
            in instances.items()
        }

        for wc in CPU_WEIGHTS:

            weights = np.array([
                wc,
                (1.0 - wc) / 2,
                (1.0 - wc) / 2
            ])

            for train_model in MODELS:

                instance = instances[train_model]

                start = perf_counter()

                assignment = schedule_joint(
                    instance,
                    weights
                )

                runtime = perf_counter() - start

                if np.any(assignment < 0):

                    print(
                        f"FAILED: {train_model}, "
                        f"wc={wc}",
                        flush=True
                    )

                    continue

                np.save(
                    RESULTS / (
                        f"assignment_{hour}_"
                        f"{RHO:.2f}_"
                        f"sensitivity_{train_model}_"
                        f"{wc:.3f}.npy"
                    ),
                    assignment
                )

                for eval_model in MODELS:

                    eval_instance = instances[
                        eval_model
                    ]

                    metrics = evaluate_joint(
                        eval_instance,
                        assignment,
                        weights
                    )

                    assert metrics["feasible"]

                    historical_j = historical[
                        eval_model
                    ]["objective"]

                    reduction = 100 * (
                        1
                        - metrics["objective"]
                        / historical_j
                    )

                    strong_gap = 100 * (
                        metrics["objective"]
                        / bounds[eval_model]
                        - 1
                    )

                    records.append({
                        "hour": hour,
                        "rho": RHO,
                        "cpu_weight": wc,

                        "optimization_model":
                            train_model,

                        "evaluation_model":
                            eval_model,

                        "pressure_reduction_pct":
                            reduction,

                        "strong_pressure_gap_pct":
                            strong_gap,

                        "runtime_sec":
                            runtime,

                        **metrics
                    })

                    print(
                        f"wc={wc:.2f} | "
                        f"{train_model:10s} -> "
                        f"{eval_model:10s} | "
                        f"reduction={reduction:.3f}% | "
                        f"CPU std="
                        f"{metrics['cpu_std_pct']:.3f}",
                        flush=True
                    )

        pd.DataFrame(records).to_csv(
            RESULTS / "sensitivity_experiment.csv",
            index=False
        )

    df = pd.DataFrame(records)

    for wc in CPU_WEIGHTS:

        subset = df[
            df["cpu_weight"] == wc
        ]

        print(
            f"\n===== CPU WEIGHT {wc:.2f} ====="
        )

        print("\nPressure reduction (%):")

        print(
            subset.pivot_table(
                index="optimization_model",
                columns="evaluation_model",
                values="pressure_reduction_pct",
                aggfunc="mean"
            ).round(4).to_string()
        )

        print("\nJoint certified gap (%):")

        print(
            subset.pivot_table(
                index="optimization_model",
                columns="evaluation_model",
                values="joint_gap_pct",
                aggfunc="mean"
            ).round(4).to_string()
        )

        print("\nCPU allocation std. dev.:")

        print(
            subset.groupby(
                "optimization_model"
            )["cpu_std_pct"]
            .mean()
            .round(4)
            .to_string()
        )

        print("\nEvaluation counts:")

        print(
            subset.pivot_table(
                index="optimization_model",
                columns="evaluation_model",
                values="hour",
                aggfunc="count"
            ).to_string()
        )


if __name__ == "__main__":
    run()
