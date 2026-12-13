from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import (
    load_instance,
    calculate_pressure,
    DATA_DIR
)

from .objective import dimension_lower_bound


HOURS = [162, 168, 180, 186]
RHOS = [1.5, 1.85]

ALPHA = 0.5
PRESSURE_MODEL = "miss_rate"

ALGORITHMS = [
    "historical",
    "ffd",
    "bfd",
    "cpu_balance",
    "cache_aware",
    "multi_resource",
    "local_search"
]

RESULTS = Path("results")



def load_future_profile(instance):

    future = pd.read_csv(
        DATA_DIR
        / f"evaluation_{instance.hour}.csv"
    )

    assert future["container_id"].is_unique

    # Preserve the exact workload ordering
    # used when constructing assignments.
    future = future.set_index(
        "container_id"
    ).reindex(instance.workload_ids)

    required = ["cpu", "mpki", "bw", "cpi"]

    valid = (
        future[required].notna().all(axis=1)
        & np.isfinite(future[required]).all(axis=1)
        & (future["counter_rows"] >= 10)
        & (future["cpi"] > 0)
        & (future["cpu"] >= 0)
        & (future["mpki"] >= 0)
        & (future["bw"] >= 0)
    ).to_numpy()

    if not valid.any():
        raise ValueError("No valid future profiles")

    matched = future.loc[valid]

    # Use historical normalization scales.
    # Never fit normalization on future data.
    cache = calculate_pressure(
        matched,
        instance.pressure_model
    ) / instance.cache_scale

    bandwidth = (
        matched["bw"].to_numpy(
            dtype=np.float64
        )
        / instance.bandwidth_scale
    )

    return valid, cache, bandwidth


def evaluate_pressure(
    assignment,
    cache,
    bandwidth,
    m,
    alpha
):

    q_load = np.bincount(
        assignment,
        weights=cache,
        minlength=m
    )

    b_load = np.bincount(
        assignment,
        weights=bandwidth,
        minlength=m
    )

    score = (
        alpha * np.dot(q_load, q_load)
        + (1 - alpha)
        * np.dot(b_load, b_load)
    )

    return {
        "objective": float(score),
        "cache_std": float(q_load.std()),
        "cache_p95": float(
            np.percentile(q_load, 95)
        ),
        "cache_max": float(q_load.max()),
        "bw_std": float(b_load.std()),
        "bw_p95": float(
            np.percentile(b_load, 95)
        ),
        "bw_max": float(b_load.max())
    }


def run():

    records = []
    for hour in HOURS:

        instance = load_instance(
            hour=hour,
            rho=1.85,
            pressure_model=PRESSURE_MODEL
        )

        valid, future_cache, future_bw = (
            load_future_profile(instance)
        )

        coverage = valid.mean()

        # Evaluate historical and future profiles
        # on exactly the same workload subset.
        past_cache = instance.cache[valid]
        past_bw = instance.bandwidth[valid]

        historical = instance.historical[valid]

        past_reference = evaluate_pressure(
            historical,
            past_cache,
            past_bw,
            instance.m,
            ALPHA
        )

        future_reference = evaluate_pressure(
            historical,
            future_cache,
            future_bw,
            instance.m,
            ALPHA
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

        print(
            f"\n===== HOUR {hour} =====",
            flush=True
        )

        print(
            f"Matched workloads: "
            f"{valid.sum()}/{instance.n} "
            f"({100 * coverage:.2f}%)"
        )

        for rho in RHOS:

            instance.rho = rho

            print(f"\n--- RHO {rho:.2f} ---")

            for algorithm in ALGORITHMS:

                if algorithm == "historical":
                    full_assignment = (
                        instance.historical
                    )

                else:
                    path = RESULTS / (
                        f"assignment_{hour}_"
                        f"{rho:.2f}_{algorithm}.npy"
                    )

                    if not path.exists():
                        print(f"Missing: {path}")
                        continue

                    full_assignment = np.load(path)

                assert full_assignment.shape == (
                    instance.n,
                )

                assert np.all(full_assignment >= 0)
                assert np.all(
                    full_assignment < instance.m
                )

                assignment = full_assignment[valid]

                past = evaluate_pressure(
                    assignment,
                    past_cache,
                    past_bw,
                    instance.m,
                    ALPHA
                )

                future = evaluate_pressure(
                    assignment,
                    future_cache,
                    future_bw,
                    instance.m,
                    ALPHA
                )

                past_reduction = 100 * (
                    1 - past["objective"]
                    / past_reference["objective"]
                )

                future_reduction = 100 * (
                    1 - future["objective"]
                    / future_reference["objective"]
                )

                future_gap = (
                    100 * (
                        future["objective"]
                        / future_bound - 1
                    )
                    if future_bound > 0
                    else np.nan
                )

                record = {
                    "hour": hour,
                    "rho": rho,
                    "algorithm": algorithm,
                    "coverage": coverage,
                    "matched_workloads": int(
                        valid.sum()
                    ),

                    "past_reduction_pct":
                        past_reduction,

                    "future_reduction_pct":
                        future_reduction,

                    "reduction_loss_pp":
                        past_reduction
                        - future_reduction,

                    "future_bound_gap_pct":
                        future_gap
                }

                record.update({
                    f"past_{key}": value
                    for key, value in past.items()
                })

                record.update({
                    f"future_{key}": value
                    for key, value in future.items()
                })

                records.append(record)

                print(
                    f"{algorithm:16s} | "
                    f"past={past_reduction:8.3f}% | "
                    f"future={future_reduction:8.3f}% | "
                    f"future gap={future_gap:8.3f}%",
                    flush=True
                )


    df = pd.DataFrame(records)

    df.to_csv(
        RESULTS / "future_evaluation.csv",
        index=False
    )

    columns = [
        "coverage",
        "past_reduction_pct",
        "future_reduction_pct",
        "reduction_loss_pp",
        "future_bound_gap_pct",
        "future_cache_std",
        "future_bw_std"
    ]

    print("\n===== MEAN RESULTS =====\n")

    print(
        df.groupby(["rho", "algorithm"])[columns]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
