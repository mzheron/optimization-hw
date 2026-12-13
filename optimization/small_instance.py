import numpy as np

from dataclasses import replace

from .dataset import load_instance


def sample_instance(
    hour=162,
    machines=3,
    workloads_per_machine=4,
    seed=42,
    rho=1.85
):

    original = load_instance(
        hour=hour,
        rho=rho,
        pressure_model="miss_rate"
    )

    rng = np.random.default_rng(seed)

    counts = np.bincount(
        original.historical,
        minlength=original.m
    )

    eligible = np.flatnonzero(
        counts >= workloads_per_machine
    )

    if len(eligible) < machines:

        raise ValueError(
            "Insufficient eligible machines"
        )

    selected_hosts = np.sort(
        rng.choice(
            eligible,
            size=machines,
            replace=False
        )
    )

    selected_workloads = []
    historical = []

    for j, host in enumerate(selected_hosts):

        candidates = np.flatnonzero(
            original.historical == host
        )

        chosen = np.sort(
            rng.choice(
                candidates,
                size=workloads_per_machine,
                replace=False
            )
        )

        selected_workloads.extend(chosen)

        historical.extend(
            [j] * workloads_per_machine
        )

    selected_workloads = np.asarray(
        selected_workloads,
        dtype=np.int64
    )

    historical = np.asarray(
        historical,
        dtype=np.int64
    )

    # Preserve CPU demand from workloads
    # outside the selected movable subset.
    original_cpu_load = (
        original.fixed_cpu
        + np.bincount(
            original.historical,
            weights=original.cpu,
            minlength=original.m
        )
    )

    selected_cpu = np.bincount(
        historical,
        weights=original.cpu[selected_workloads],
        minlength=machines
    )

    fixed_cpu = (
        original_cpu_load[selected_hosts]
        - selected_cpu
    )

    instance = replace(
        original,

        workload_ids=original.workload_ids[
            selected_workloads
        ].copy(),

        machine_ids=original.machine_ids[
            selected_hosts
        ].copy(),

        cpu=original.cpu[
            selected_workloads
        ].copy(),

        cache=original.cache[
            selected_workloads
        ].copy(),

        bandwidth=original.bandwidth[
            selected_workloads
        ].copy(),

        capacity=original.capacity[
            selected_hosts
        ].copy(),

        fixed_cpu=fixed_cpu,

        historical=historical,

        fixed_count=int(
            counts[selected_hosts].sum()
            - len(selected_workloads)
        )
    )

    return instance
