import numpy as np

from numba import njit

from .objective import calculate_loads, evaluate


EPS = 1e-8


@njit(cache=True)
def _migration_pass(
    order,
    assignment,
    moved,
    cpu,
    cache,
    bandwidth,
    cpu_load,
    cache_load,
    bw_load,
    limit,
    alpha,
    budget
):
    m = len(limit)

    accepted = 0
    improvement = 0.0
    examined = 0

    for k in range(len(order)):

        if accepted >= budget:
            break

        i = order[k]

        if moved[i]:
            continue

        examined += 1

        source = assignment[i]

        c = cpu[i]
        q = cache[i]
        b = bandwidth[i]

        best_target = -1
        best_gain = 0.0

        for target in range(m):

            if target == source:
                continue

            if cpu_load[target] + c > limit[target] + EPS:
                continue

            gain_cache = (
                2.0 * q * (
                    cache_load[source]
                    - cache_load[target]
                    - q
                )
            )

            gain_bw = (
                2.0 * b * (
                    bw_load[source]
                    - bw_load[target]
                    - b
                )
            )

            gain = (
                alpha * gain_cache
                + (1.0 - alpha) * gain_bw
            )

            if gain > best_gain + EPS:
                best_gain = gain
                best_target = target

        if best_target == -1:
            continue

        assignment[i] = best_target
        moved[i] = True

        cpu_load[source] -= c
        cpu_load[best_target] += c

        cache_load[source] -= q
        cache_load[best_target] += q

        bw_load[source] -= b
        bw_load[best_target] += b

        accepted += 1
        improvement += best_gain

    return accepted, improvement, examined


def migration_priority(
    instance,
    assignment,
    cache_load,
    bw_load,
    alpha
):
    q = instance.cache
    b = instance.bandwidth

    return 2.0 * (
        alpha * q * (
            cache_load[assignment] - q
        )
        + (1.0 - alpha) * b * (
            bw_load[assignment] - b
        )
    )


def optimize_migrations(
    instance,
    budgets,
    alpha=0.5,
    batch_size=256,
    verbose=True
):
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid alpha")

    if batch_size <= 0:
        raise ValueError("Invalid batch size")

    budgets = sorted(set(int(k) for k in budgets))

    if any(k < 0 or k > instance.n for k in budgets):
        raise ValueError("Invalid migration budget")

    assignment = instance.historical.copy()

    initial = evaluate(
        instance,
        assignment,
        alpha
    )

    if not initial["feasible"]:
        raise ValueError(
            "Historical placement must be feasible"
        )

    moved = np.zeros(
        instance.n,
        dtype=np.bool_
    )

    cpu_load, cache_load, bw_load = calculate_loads(
        instance,
        assignment
    )

    limit = instance.rho * instance.capacity

    total_moves = 0
    total_examined = 0

    previous_objective = initial["objective"]

    checkpoints = []
    exhausted = False

    for budget in budgets:

        while total_moves < budget and not exhausted:

            priority = migration_priority(
                instance,
                assignment,
                cache_load,
                bw_load,
                alpha
            )

            priority[moved] = -np.inf

            order = np.argsort(
                -priority,
                kind="stable"
            ).astype(np.int64)

            remaining = budget - total_moves

            accepted, gain, examined = _migration_pass(
                order,
                assignment,
                moved,
                instance.cpu,
                instance.cache,
                instance.bandwidth,
                cpu_load,
                cache_load,
                bw_load,
                limit,
                alpha,
                min(batch_size, remaining)
            )

            total_moves += accepted
            total_examined += examined

            # Recalculate loads to avoid numerical drift.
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

            assert metrics["feasible"]

            assert metrics["migrations"] == total_moves

            assert np.isclose(
                previous_objective - current_objective,
                gain,
                rtol=1e-6,
                atol=1e-5
            )

            assert current_objective <= (
                previous_objective + 1e-5
            )

            previous_objective = current_objective

            if accepted == 0:
                exhausted = True

        metrics = evaluate(
            instance,
            assignment,
            alpha
        )

        reduction = 100.0 * (
            1.0
            - metrics["objective"]
            / initial["objective"]
        )

        record = {
            "budget": budget,
            "budget_pct": 100.0 * budget / instance.n,
            "migration_pct": (
                100.0 * total_moves / instance.n
            ),
            "improvement_pct": reduction,
            "examined": total_examined,
            "exhausted": exhausted,
            **metrics
        }

        checkpoints.append((
            record,
            assignment.copy()
        ))

        if verbose:
            print(
                f"Budget={budget:6d} | "
                f"moves={total_moves:6d} | "
                f"reduction={reduction:8.4f}% | "
                f"J={metrics['objective']:12.4f}",
                flush=True
            )

    return checkpoints
