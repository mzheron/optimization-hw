import numpy as np

from numba import njit

from .objective import calculate_loads, evaluate


EPS = 1e-8


@njit(cache=True)
def _relocation_pass(
    order,
    assignment,
    cpu,
    cache,
    bandwidth,
    cpu_load,
    cache_load,
    bw_load,
    limit,
    alpha
):
    m = len(limit)

    moves = 0
    improvement = 0.0

    for k in range(len(order)):

        i = order[k]
        source = assignment[i]

        c = cpu[i]
        q = cache[i]
        b = bandwidth[i]

        best_host = source
        best_delta = 0.0

        for target in range(m):

            if target == source:
                continue

            if cpu_load[target] + c > limit[target] + EPS:
                continue

            delta_cache = (
                2.0 * q * (
                    cache_load[target]
                    - cache_load[source]
                    + q
                )
            )

            delta_bw = (
                2.0 * b * (
                    bw_load[target]
                    - bw_load[source]
                    + b
                )
            )

            delta = (
                alpha * delta_cache
                + (1.0 - alpha) * delta_bw
            )

            if delta < best_delta - EPS:
                best_delta = delta
                best_host = target

        if best_host == source:
            continue

        # Update assignment.
        assignment[i] = best_host

        # Update CPU loads.
        cpu_load[source] -= c
        cpu_load[best_host] += c

        # Update cache loads.
        cache_load[source] -= q
        cache_load[best_host] += q

        # Update bandwidth loads.
        bw_load[source] -= b
        bw_load[best_host] += b

        moves += 1
        improvement -= best_delta

    return moves, improvement


def optimize(
    instance,
    assignment,
    alpha=0.5,
    max_passes=20,
    tolerance=1e-6,
    seed=42,
    verbose=True
):
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid alpha")

    assignment = assignment.copy()

    initial = evaluate(
        instance,
        assignment,
        alpha
    )

    if not initial["feasible"]:
        raise ValueError(
            "Local search requires a feasible solution"
        )

    cpu_load, cache_load, bw_load = calculate_loads(
        instance,
        assignment
    )

    limit = instance.rho * instance.capacity

    rng = np.random.default_rng(seed)

    history = []

    previous_objective = initial["objective"]

    for iteration in range(max_passes):

        order = rng.permutation(instance.n)

        moves, predicted_improvement = _relocation_pass(
            order,
            assignment,
            instance.cpu,
            instance.cache,
            instance.bandwidth,
            cpu_load,
            cache_load,
            bw_load,
            limit,
            alpha
        )

        # Recompute loads to eliminate accumulated
        # floating-point error.
        cpu_load, cache_load, bw_load = calculate_loads(
            instance,
            assignment
        )

        metrics = evaluate(
            instance,
            assignment,
            alpha
        )

        current_objective = metrics["objective"]

        actual_improvement = (
            previous_objective - current_objective
        )

        relative_improvement = (
            actual_improvement
            / max(previous_objective, EPS)
        )

        assert metrics["feasible"]

        assert np.isclose(
            predicted_improvement,
            actual_improvement,
            rtol=1e-6,
            atol=1e-5
        )

        assert current_objective <= (
            previous_objective + 1e-5
        )

        history.append({
            "pass": iteration + 1,
            "moves": moves,
            "objective": current_objective,
            "bound_gap_pct": metrics["bound_gap_pct"],
            "improvement_pct": (
                100 * relative_improvement
            )
        })

        if verbose:
            print(
                f"Pass {iteration + 1:2d} | "
                f"moves={moves:6d} | "
                f"J={current_objective:12.4f} | "
                f"gap={metrics['bound_gap_pct']:8.4f}% | "
                f"improvement="
                f"{100 * relative_improvement:.6f}%",
                flush=True
            )

        previous_objective = current_objective

        if moves == 0:
            break

        if relative_improvement < tolerance:
            break

    return assignment, history
