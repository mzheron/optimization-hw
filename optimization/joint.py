import numpy as np

from numba import njit

from .objective import (
    dimension_lower_bound,
    evaluate
)


EPS = 1e-8


def resource_bounds(instance):

    # All machines in our dataset have
    # the same CPU capacity.
    if not np.allclose(
        instance.capacity,
        instance.capacity[0]
    ):
        raise ValueError(
            "CPU bound assumes homogeneous hosts"
        )

    total_cpu = (
        instance.cpu.sum()
        + instance.fixed_cpu.sum()
    )

    cpu_bound = (
        total_cpu / instance.capacity[0]
    ) ** 2 / instance.m

    cache_bound, _ = dimension_lower_bound(
        instance.cache,
        instance.m
    )

    bw_bound, _ = dimension_lower_bound(
        instance.bandwidth,
        instance.m
    )

    bounds = np.array([
        cpu_bound,
        cache_bound,
        bw_bound
    ])

    if np.any(bounds <= 0):
        raise ValueError(
            "Resource bounds must be positive"
        )

    return bounds


@njit(cache=True)
def _joint_greedy(
    order,
    cpu,
    resources,
    fixed_resources,
    capacity,
    fixed_cpu,
    rho
):

    n = len(cpu)
    m = len(capacity)

    assignment = np.full(
        n, -1, dtype=np.int64
    )

    loads = fixed_resources.copy()
    cpu_load = fixed_cpu.copy()

    limit = rho * capacity

    for k in range(n):

        i = order[k]

        best_host = -1
        best_score = np.inf
        best_tie = np.inf

        for j in range(m):

            resulting_cpu = (
                cpu_load[j] + cpu[i]
            )

            if resulting_cpu > limit[j] + EPS:
                continue

            score = 0.0

            for d in range(3):
                score += (
                    resources[i, d]
                    * loads[j, d]
                )

            tie = (
                resulting_cpu / capacity[j]
            )

            if (
                score < best_score - EPS
                or (
                    abs(score - best_score) <= EPS
                    and tie < best_tie - EPS
                )
            ):
                best_score = score
                best_tie = tie
                best_host = j

        if best_host == -1:
            return assignment

        assignment[i] = best_host

        cpu_load[best_host] += cpu[i]

        for d in range(3):
            loads[best_host, d] += resources[i, d]

    return assignment


def schedule_joint(
    instance,
    weights
):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    if weights.shape != (3,):
        raise ValueError("Expected three weights")

    if np.any(weights < 0):
        raise ValueError("Negative weight")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must sum to one")

    bounds = resource_bounds(instance)

    # Multiplying all dimensions by the same
    # constant preserves the minimizer and
    # keeps numerical values well-scaled.
    scales = np.sqrt(
        instance.m * weights / bounds
    )

    resources = np.column_stack([
        instance.cpu / instance.capacity[0],
        instance.cache,
        instance.bandwidth
    ])

    resources *= scales

    fixed_resources = np.zeros(
        (instance.m, 3),
        dtype=np.float64
    )

    fixed_resources[:, 0] = (
        instance.fixed_cpu
        / instance.capacity[0]
        * scales[0]
    )

    priority = np.linalg.norm(
        resources,
        axis=1
    )

    order = np.lexsort((
        -instance.cpu,
        -priority
    )).astype(np.int64)

    return _joint_greedy(
        order,
        instance.cpu,
        resources,
        fixed_resources,
        instance.capacity,
        instance.fixed_cpu,
        instance.rho
    )


def evaluate_joint(
    instance,
    assignment,
    weights
):

    metrics = evaluate(
        instance,
        assignment,
        alpha=0.5
    )

    bounds = resource_bounds(instance)

    cpu_load = (
        instance.fixed_cpu
        + np.bincount(
            assignment,
            weights=instance.cpu,
            minlength=instance.m
        )
    ) / instance.capacity

    cache_load = np.bincount(
        assignment,
        weights=instance.cache,
        minlength=instance.m
    )

    bw_load = np.bincount(
        assignment,
        weights=instance.bandwidth,
        minlength=instance.m
    )

    components = np.array([
        np.dot(cpu_load, cpu_load),
        np.dot(cache_load, cache_load),
        np.dot(bw_load, bw_load)
    ])

    normalized = components / bounds

    joint_objective = np.dot(
        weights,
        normalized
    )

    return {
        **metrics,

        "joint_objective":
            float(joint_objective),

        "joint_gap_pct":
            100 * (joint_objective - 1),

        "cpu_gap_pct":
            100 * (normalized[0] - 1),

        "cache_gap_pct":
            100 * (normalized[1] - 1),

        "bw_gap_pct":
            100 * (normalized[2] - 1)
    }
