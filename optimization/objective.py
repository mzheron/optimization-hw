import numpy as np

def calculate_loads(instance, assignment):
    assignment = np.asarray(assignment)

    if assignment.shape != (instance.n,):
        raise ValueError("Invalid assignment shape")

    if not np.issubdtype(assignment.dtype, np.integer):
        raise ValueError("Assignment must contain integers")

    if np.any(assignment < 0):
        raise ValueError("Unassigned workloads exist")

    if np.any(assignment >= instance.m):
        raise ValueError("Invalid machine index")

    cpu = instance.fixed_cpu + np.bincount(
        assignment,
        weights=instance.cpu,
        minlength=instance.m
    )

    cache = np.bincount(
        assignment,
        weights=instance.cache,
        minlength=instance.m
    )

    bandwidth = np.bincount(
        assignment,
        weights=instance.bandwidth,
        minlength=instance.m
    )

    return cpu, cache, bandwidth


def objective(instance, assignment, alpha=0.5):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    _, cache, bandwidth = calculate_loads(
        instance,
        assignment
    )

    return float(
        alpha * np.dot(cache, cache)
        + (1 - alpha) * np.dot(bandwidth, bandwidth)
    )


def lower_bound(instance, alpha=0.5):
    cache_bound = (
        instance.cache.sum() ** 2 / instance.m
    )

    bandwidth_bound = (
        instance.bandwidth.sum() ** 2 / instance.m
    )

    return float(
        alpha * cache_bound
        + (1 - alpha) * bandwidth_bound
    )


def evaluate(instance, assignment, alpha=0.5):
    cpu, cache, bandwidth = calculate_loads(
        instance,
        assignment
    )

    limit = instance.rho * instance.capacity

    violation = np.maximum(cpu - limit, 0)

    score = objective(
        instance,
        assignment,
        alpha
    )

    bound = lower_bound(instance, alpha)

    return {
        "feasible": bool(np.all(violation <= 1e-8)),

        "objective": score,
        "lower_bound": bound,

        "bound_gap_pct": (
            100 * (score / bound - 1)
            if bound > 0 else np.nan
        ),

        "cpu_allocation_pct": (
            100 * cpu.sum() / instance.capacity.sum()
        ),

        "cpu_max_pct": (
            100 * np.max(cpu / instance.capacity)
        ),

        "cpu_std_pct": (
            100 * np.std(cpu / instance.capacity)
        ),

        "violating_hosts": int(
            np.count_nonzero(violation > 1e-8)
        ),

        "violation_cores": float(violation.sum()),

        "active_hosts": int(np.count_nonzero(cpu > 0)),

        "cache_mean": float(cache.mean()),
        "cache_std": float(cache.std()),
        "cache_p95": float(np.percentile(cache, 95)),
        "cache_max": float(cache.max()),

        "bw_mean": float(bandwidth.mean()),
        "bw_std": float(bandwidth.std()),
        "bw_p95": float(np.percentile(bandwidth, 95)),
        "bw_max": float(bandwidth.max()),

        "migrations": int(np.count_nonzero(
            assignment != instance.historical
        ))
    }


def dimension_lower_bound(values, m):
    values = np.sort(
        np.asarray(values, dtype=np.float64)
    )[::-1]

    remaining_pressure = float(values.sum())
    remaining_hosts = m

    bound = 0.0
    heavy_count = 0

    for w in values:

        if remaining_hosts <= 1:
            break

        average = (
            remaining_pressure / remaining_hosts
        )

        if w <= average:
            break

        bound += w * w

        remaining_pressure -= w
        remaining_hosts -= 1
        heavy_count += 1

    bound += (
        remaining_pressure ** 2
        / remaining_hosts
    )

    return bound, heavy_count


def strong_lower_bound(instance, alpha=0.5):

    cache_bound, heavy_cache = dimension_lower_bound(
        instance.cache,
        instance.m
    )

    bw_bound, heavy_bw = dimension_lower_bound(
        instance.bandwidth,
        instance.m
    )

    bound = (
        alpha * cache_bound
        + (1.0 - alpha) * bw_bound
    )

    return {
        "bound": bound,
        "cache_bound": cache_bound,
        "bw_bound": bw_bound,
        "heavy_cache": heavy_cache,
        "heavy_bw": heavy_bw
    }


def migration_bound_curve(instance, alpha=0.5):

    historical = instance.historical

    _, cache_load, bw_load = calculate_loads(
        instance,
        historical
    )

    historical_objective = objective(
        instance,
        historical,
        alpha
    )

    unrestricted_bound = strong_lower_bound(
        instance,
        alpha
    )["bound"]

    q = instance.cache
    b = instance.bandwidth

    upper_gains = 2.0 * (
        alpha * q * (
            cache_load[historical] - q
        )
        + (1.0 - alpha) * b * (
            bw_load[historical] - b
        )
    )

    # Guard against floating-point roundoff.
    upper_gains = np.maximum(
        upper_gains,
        0.0
    )

    upper_gains = np.sort(
        upper_gains
    )[::-1]

    cumulative_gain = np.concatenate([
        np.array([0.0]),
        np.cumsum(upper_gains)
    ])

    bounds = np.maximum(
        unrestricted_bound,
        historical_objective - cumulative_gain
    )

    assert np.all(
        np.diff(bounds) <= 1e-8
    )

    return bounds
