import numpy as np

from numba import njit


FFD = 0
BFD = 1
CPU_BALANCE = 2
RESOURCE_AWARE = 3

EPS = 1e-8


@njit(cache=True)
def _greedy(
    order,
    cpu,
    cache,
    bandwidth,
    capacity,
    fixed_cpu,
    rho,
    mode,
    alpha
):
    n = len(cpu)
    m = len(capacity)

    assignment = np.full(n, -1, dtype=np.int64)

    cpu_load = fixed_cpu.copy()
    cache_load = np.zeros(m, dtype=np.float64)
    bw_load = np.zeros(m, dtype=np.float64)

    limit = rho * capacity

    for k in range(n):

        i = order[k]

        best_host = -1
        best_score = np.inf
        best_tie = np.inf

        for j in range(m):

            resulting_cpu = cpu_load[j] + cpu[i]

            if resulting_cpu > limit[j] + EPS:
                continue

            if mode == FFD:
                best_host = j
                break

            elif mode == BFD:
                score = limit[j] - resulting_cpu

            elif mode == CPU_BALANCE:
                score = resulting_cpu / capacity[j]

            else:
                score = (
                    alpha * cache[i] * cache_load[j]
                    + (1.0 - alpha)
                    * bandwidth[i] * bw_load[j]
                )

            # Prefer lower CPU utilization on ties.
            tie = resulting_cpu / capacity[j]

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
            # Return a partial assignment on failure.
            return assignment

        assignment[i] = best_host

        cpu_load[best_host] += cpu[i]
        cache_load[best_host] += cache[i]
        bw_load[best_host] += bandwidth[i]

    return assignment


def schedule(instance, algorithm, alpha=0.5):

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    residual = instance.available_capacity

    if np.any(residual < -EPS):
        raise ValueError(
            "Infeasible fixed CPU loads"
        )

    if residual.sum() + EPS < instance.cpu.sum():
        raise ValueError(
            "Insufficient total CPU capacity"
        )

    if instance.cpu.max() > residual.max() + EPS:
        raise ValueError(
            "Largest workload cannot fit"
        )

    if algorithm == "ffd":
        mode = FFD
        priority = instance.cpu

    elif algorithm == "bfd":
        mode = BFD
        priority = instance.cpu

    elif algorithm == "cpu_balance":
        mode = CPU_BALANCE
        priority = instance.cpu

    elif algorithm == "cache_aware":
        mode = RESOURCE_AWARE
        alpha = 1.0
        priority = instance.cache

    elif algorithm == "multi_resource":
        mode = RESOURCE_AWARE

        priority = np.sqrt(
            alpha * instance.cache ** 2
            + (1.0 - alpha) * instance.bandwidth ** 2
        )

    else:
        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )

    # Primary ordering: decreasing priority.
    # Secondary ordering: decreasing CPU request.
    order = np.lexsort((
        -instance.cpu,
        -priority
    )).astype(np.int64)

    return _greedy(
        order,
        instance.cpu,
        instance.cache,
        instance.bandwidth,
        instance.capacity,
        instance.fixed_cpu,
        instance.rho,
        mode,
        alpha
    )
