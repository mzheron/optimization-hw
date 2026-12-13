from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA = Path("data/prepared")
HOURS = [162, 168, 180, 186]

frames = []

for hour in HOURS:
    d = pd.read_csv(
        DATA / f"interference_{hour}.csv"
    )

    d["hour"] = hour

    # CPU utilization fraction.
    # Not yet interpreted as effective core usage.
    d["u"] = d["cpu"] / 100.0

    # Candidate cache demand proxies.
    d["q1"] = d["mpki"]
    d["q2"] = d["u"] * d["mpki"]
    d["q3"] = (
        d["u"] * d["mpki"]
        / d["cpi"].clip(lower=0.01)
    )

    for q in ["q1", "q2", "q3"]:
        total = (
            d.groupby("machine_id")[q]
            .transform("sum")
        )

        d[f"neighbor_{q}"] = total - d[q]

        d[f"pressure_{q}"] = (
            d[q] * d[f"neighbor_{q}"]
        )

    frames.append(d)

data = pd.concat(frames, ignore_index=True)

# Model feature sets
R0 = [
    "cpi"
]

R1 = R0 + [
    "cpu",
    "mem",
    "mpki",
    "bw",
    "cpu_cores"
]

R2 = R1 + [
    "neighbors",
    "neighbor_mpki",
    "neighbor_bw",
    "neighbor_cpu",
    "mpki_pressure",
    "bw_pressure"
]

R3 = R2 + [
    "q2",
    "neighbor_q2",
    "pressure_q2"
]

R4 = R3 + [
    "q3",
    "neighbor_q3",
    "pressure_q3"
]

MODELS = {
    "R0": R0,
    "R1": R1,
    "R2": R2,
    "R3": R3,
    "R4": R4
}

results = []

# Forward-chaining temporal evaluation.
for test_hour in HOURS[1:]:

    train = data[data.hour < test_hour]
    test = data[data.hour == test_hour]

    y_train = train["future_cpi"]- train["cpi"]
    y_test = test["future_cpi"]

    print(f"\n===== TEST HOUR {test_hour} =====")
    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    predictions = {
        "Persistence": test["cpi"].to_numpy()
    }

    for name, features in MODELS.items():

        model = HistGradientBoostingRegressor(
            max_iter=150,
            max_leaf_nodes=31,
            learning_rate=0.05,
            min_samples_leaf=100,
            l2_regularization=1.0,
            random_state=42,
            early_stopping=False
        )

        model.fit(train[features], y_train)

        predictions[name] = (
            test["cpi"].to_numpy() + model.predict(test[features]))

    for name, pred in predictions.items():

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(
            mean_squared_error(y_test, pred)
        )
        r2 = r2_score(y_test, pred)

        results.append({
            "hour": test_hour,
            "model": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })

        print(
            f"{name:12s} "
            f"MAE={mae:.6f} "
            f"RMSE={rmse:.6f} "
            f"R2={r2:.6f}"
        )

results = pd.DataFrame(results)

print("\n===== MEAN RESULTS =====")
print(
    results.groupby("model")[
        ["mae", "rmse", "r2"]
    ].mean().round(6)
)

results.to_csv(
    DATA / "model_validation.csv",
    index=False
)
