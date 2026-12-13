from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import load_instance
from .objective import evaluate
from .local_search import optimize


HOURS = [162, 168, 180, 186]
RHOS = [1.5, 1.85]

ALPHA = 0.5

RESULTS = (
    Path(__file__).resolve().parents[1]
    / "results"
)

records = []
histories = []


def run():

    # Compile the relocation kernel before timing.
    warmup = load_instance(
        hour=162,
        rho=1.85,
        pressure_model="miss_rate"
    )

    warmup_assignment = np.load(
        RESULTS
        / "assignment_162_1.85_multi_resource.npy"
    )

    print("Compiling local search kernel...", flush=True)

    optimize(
        warmup,
        warmup_assignment,
        max_passes=1,
        verbose=False
    )

    for hour in HOURS:

        instance = load_instance(
            hour=hour,
            pressure_model="miss_rate"
        )

        for rho in RHOS:

            instance.rho = rho

            print(
                f"\n===== HOUR {hour} | "
                f"RHO {rho:.2f} =====",
                flush=True
            )

            initial_assignment = np.load(
                RESULTS / (
                    f"assignment_{hour}_"
                    f"{rho:.2f}_multi_resource.npy"
                )
            )

            before = evaluate(
                instance,
                initial_assignment,
                ALPHA
            )

            start = perf_counter()

            assignment, history = optimize(
                instance,
                initial_assignment,
                alpha=ALPHA,
                max_passes=20,
                tolerance=1e-6,
                seed=42
            )

            runtime = perf_counter() - start

            after = evaluate(
                instance,
                assignment,
                ALPHA
            )

            historical = evaluate(
                instance,
                instance.historical,
                ALPHA
            )

            record = {
                "hour": hour,
                "rho": rho,
                "initial_objective": before["objective"],
                "initial_gap_pct": before["bound_gap_pct"],
                "runtime_sec": runtime,
                "passes": len(history),
                "total_moves": sum(
                    h["moves"] for h in history
                ),
                "local_improvement_pct": 100 * (
                    1 - after["objective"]
                    / before["objective"]
                ),
                "historical_improvement_pct": 100 * (
                    1 - after["objective"]
                    / historical["objective"]
                )
            }

            record.update(after)

            records.append(record)

            for h in history:
                histories.append({
                    "hour": hour,
                    "rho": rho,
                    **h
                })

            np.save(
                RESULTS / (
                    f"assignment_{hour}_"
                    f"{rho:.2f}_local_search.npy"
                ),
                assignment
            )

            pd.DataFrame(records).to_csv(
                RESULTS / "local_search.csv",
                index=False
            )

            pd.DataFrame(histories).to_csv(
                RESULTS / "local_search_history.csv",
                index=False
            )

            print(
                f"\nInitial gap: "
                f"{before['bound_gap_pct']:.4f}%"
            )

            print(
                f"Final gap: "
                f"{after['bound_gap_pct']:.4f}%"
            )

            print(f"Runtime: {runtime:.4f}s")

    df = pd.DataFrame(records)

    columns = [
        "initial_gap_pct",
        "bound_gap_pct",
        "local_improvement_pct",
        "historical_improvement_pct",
        "passes",
        "total_moves",
        "runtime_sec"
    ]

    print("\n===== MEAN RESULTS =====")

    print(
        df.groupby("rho")[columns]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
