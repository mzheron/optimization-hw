import numpy as np

from numba import njit

from .joint import _joint_greedy
from .joint_migration import build_resources


EPS = 1e-8


@njit(cache=True)
def _random_placement(
    order,
    cpu,
    capacity,
    fixed_cpu,
    rho,
    seed
):

    np.random.seed(seed)

    n = len(cpu)
    m = len(capacity)

    assignment = np.full(
        n, -1, dtype=np.int64
    )

    cpu_load = fixed_cpu.copy()
    limit = rho * capacity

    feasible_hosts = np.empty(
        m, dtype=np.int64
    )

    for k in range(n):

        i = order[k]
        count = 0

        for j in range(m):

            if (
                cpu_load[j] + cpu[i]
                <= limit[j] + EPS
            ):

                feasible_hosts[count] = j
                count += 1

        if count == 0:
            return assignment

        selected = np.random.randint(count)

        host = feasible_hosts[selected]

        assignment[i] = host
        cpu_load[host] += cpu[i]

    return assignment


def schedule_ablation(
    instance,
    weights,
    method,
    seed=42
):

    rng = np.random.default_rng(seed)

    resources, fixed = build_resources(
        instance,
        weights
    )

    if method == "random_placement":

        order = rng.permutation(
            instance.n
        ).astype(np.int64)

        return _random_placement(
            order,
            instance.cpu,
            instance.capacity,
            instance.fixed_cpu,
            instance.rho,
            seed
        )

    elif method == "random_order_joint":

        order = rng.permutation(
            instance.n
        ).astype(np.int64)

    elif method == "cpu_order_joint":

        order = np.argsort(
            -instance.cpu,
            kind="stable"
        ).astype(np.int64)

    elif method == "joint_greedy":

        priority = np.linalg.norm(
            resources,
            axis=1
        )

        order = np.lexsort((
            -instance.cpu,
            -priority
        )).astype(np.int64)

    else:

        raise ValueError(
            f"Unknown method: {method}"
        )

    return _joint_greedy(
        order,
        instance.cpu,
        resources,
        fixed,
        instance.capacity,
        instance.fixed_cpu,
        instance.rho
    )
