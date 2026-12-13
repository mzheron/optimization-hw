from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/prepared")
HOURS = [162, 168, 180, 186]

FEATURES = ["mpki", "bw", "cpu", "cpi"]

for hour in HOURS:
    w = pd.read_csv(DATA / f"workloads_{hour}.csv")
    e = pd.read_csv(DATA / f"evaluation_{hour}.csv")

    w = w.dropna(subset=FEATURES).copy()

    # Historical colocated workload characteristics.
    for feature in ["mpki", "bw", "cpu"]:
        total = w.groupby("machine_id")[feature].transform("sum")

        w[f"neighbor_{feature}"] = total - w[feature]

    w["neighbors"] = (
        w.groupby("machine_id")["container_id"]
        .transform("size") - 1
    )

    # Future CPI is not used to construct neighbor features.
    e = e[
        ["container_id", "machine_id", "cpi", "counter_rows"]
    ].rename(columns={
        "cpi": "future_cpi",
        "counter_rows": "future_counter_rows"
    })

    d = w.merge(
        e,
        on=["container_id", "machine_id"],
        validate="one_to_one"
    )

    d = d[
        (d.future_counter_rows >= 10) &
        (d.cpi > 0) &
        (d.future_cpi > 0)
    ].copy()

    d["cpi_change"] = d.future_cpi - d.cpi

    d["relative_cpi_change"] = (
        d.cpi_change / d.cpi
    )

    d["mpki_pressure"] = (
        d.mpki * d.neighbor_mpki
    )

    d["bw_pressure"] = (
        d.bw * d.neighbor_bw
    )

    columns = [
        "cpi",
        "future_cpi",
        "cpi_change",
        "relative_cpi_change",
        "cpu",
        "mpki",
        "bw",
        "neighbors",
        "neighbor_mpki",
        "neighbor_bw",
        "neighbor_cpu",
        "mpki_pressure",
        "bw_pressure"
    ]

    corr = d[columns].corr(method="spearman")

    print(f"\n===== HOUR {hour} =====")
    print("Matched workloads:", len(d))

    print("\nFeature distributions:")
    print(
        d[["cpu", "mpki", "bw", "cpi"]]
        .describe(percentiles=[.5, .9, .95, .99])
        .round(4)
    )

    print("\nInterference correlations:")
    print(
        corr[[
            "future_cpi",
            "cpi_change",
            "relative_cpi_change"
        ]].round(4)
    )

    d.to_csv(
        DATA / f"interference_{hour}.csv",
        index=False
    )
