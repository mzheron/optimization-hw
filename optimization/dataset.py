from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "prepared"
)


@dataclass
class Instance:
    hour: int
    rho: float
    pressure_model: str

    # Identifiers
    workload_ids: np.ndarray
    machine_ids: np.ndarray

    # Movable workload characteristics
    cpu: np.ndarray
    cache: np.ndarray
    bandwidth: np.ndarray

    # Machine characteristics
    capacity: np.ndarray
    fixed_cpu: np.ndarray

    # Historical placement
    historical: np.ndarray

    # Normalization parameters
    cache_scale: float
    bandwidth_scale: float

    fixed_count: int

    @property
    def n(self):
        return len(self.workload_ids)

    @property
    def m(self):
        return len(self.machine_ids)

    @property
    def available_capacity(self):
        return self.rho * self.capacity - self.fixed_cpu

    @property
    def total_requested_cpu(self):
        return self.cpu.sum() + self.fixed_cpu.sum()


def calculate_pressure(df, model):
    mpki = df["mpki"].to_numpy(dtype=np.float64)
    cpu = df["cpu"].to_numpy(dtype=np.float64) / 100.0
    cpi = df["cpi"].to_numpy(dtype=np.float64)

    if model == "raw":
        return mpki

    if model == "weighted":
        return cpu * mpki

    if model == "miss_rate":
        return cpu * mpki / np.maximum(cpi, 0.01)

    raise ValueError(f"Unknown pressure model: {model}")


def normalize_pressure(values):
    # Normalize using the historical 95th percentile.
    # Do not clip large values: preserve heavy workloads.
    scale = float(np.percentile(values, 95))

    if scale <= 1e-12:
        scale = float(np.max(values))

    if scale <= 1e-12:
        scale = 1.0

    return values / scale, scale


def load_instance(
    hour=162,
    rho=1.0,
    pressure_model="miss_rate"
):
    if rho <= 0:
        raise ValueError("rho must be positive")

    snapshot = pd.read_csv(
        DATA_DIR / f"snapshot_{hour}.csv"
    )

    hosts = pd.read_csv(
        DATA_DIR / f"hosts_{hour}.csv"
    )

    hosts = hosts.sort_values(
        "machine_id"
    ).reset_index(drop=True)

    snapshot = snapshot.sort_values(
        "container_id"
    ).reset_index(drop=True)

    assert hosts["machine_id"].is_unique
    assert snapshot["container_id"].is_unique

    machine_ids = hosts["machine_id"].to_numpy()

    machine_index = {
        machine_id: i
        for i, machine_id in enumerate(machine_ids)
    }

    snapshot["host_index"] = (
        snapshot["machine_id"].map(machine_index)
    )

    if snapshot["host_index"].isna().any():
        raise ValueError("Unmatched machines in snapshot")

    snapshot["host_index"] = (
        snapshot["host_index"].astype(np.int64)
    )

    required = [
        "cpu", "mpki", "bw", "cpi"
    ]

    profiled = (
        snapshot[required].notna().all(axis=1)
        & np.isfinite(snapshot[required]).all(axis=1)
        & (snapshot["counter_rows"] >= 10)
        & (snapshot["cpi"] > 0)
        & (snapshot["cpu"] >= 0)
        & (snapshot["mpki"] >= 0)
        & (snapshot["bw"] >= 0)
    )

    movable = snapshot.loc[profiled].copy()
    fixed = snapshot.loc[~profiled].copy()

    if movable.empty:
        raise ValueError("No profiled workloads")

    capacity = hosts["capacity"].to_numpy(
        dtype=np.float64
    )

    all_cpu = snapshot["cpu_cores"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(all_cpu).all() or (all_cpu < 0).any():
        raise ValueError("Invalid CPU requests")

    if not np.isfinite(capacity).all() or (capacity <= 0).any():
        raise ValueError("Invalid machine capacities")

    fixed_cpu = np.bincount(
        fixed["host_index"].to_numpy(dtype=np.int64),
        weights=fixed["cpu_cores"].to_numpy(dtype=np.float64),
        minlength=len(hosts)
    )

    cache = calculate_pressure(
        movable,
        pressure_model
    )

    bandwidth = movable["bw"].to_numpy(
        dtype=np.float64
    )

    cache, cache_scale = normalize_pressure(cache)

    bandwidth, bandwidth_scale = normalize_pressure(
        bandwidth
    )

    instance = Instance(
        hour=hour,
        rho=rho,
        pressure_model=pressure_model,

        workload_ids=movable["container_id"].to_numpy(),
        machine_ids=machine_ids,

        cpu=movable["cpu_cores"].to_numpy(
            dtype=np.float64
        ),

        cache=cache,
        bandwidth=bandwidth,

        capacity=capacity,
        fixed_cpu=fixed_cpu,

        historical=movable["host_index"].to_numpy(
            dtype=np.int64
        ),

        cache_scale=cache_scale,
        bandwidth_scale=bandwidth_scale,

        fixed_count=len(fixed)
    )

    assert np.isclose(
        instance.total_requested_cpu,
        all_cpu.sum()
    )

    return instance
