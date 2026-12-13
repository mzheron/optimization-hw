import numpy as np

from numba import njit

from .joint import resource_bounds, evaluate_joint


EPS = 1e-8


def build_resources(instance, weights):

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

    scales = np.sqrt(
        instance.m * weights / bounds
    )

    resources = np.column_stack([
        instance.cpu / instance.capacity[0],
        instance.cache,
        instance.bandwidth
    ])

    resources *= scales

    fixed = np.zeros(
        (instance.m, resources.shape[1]),
        dtype=np.float64
    )

    fixed[:, 0] = (
        instance.fixed_cpu
        / instance.capacity[0]
        * scales[0]
    )

    return resources, fixed


def calculate_resource_loads(
    assignment,
    resources,
    fixed
):

    loads = fixed.copy()

    for d in range(resources.shape[1]):

        loads[:, d] += np.bincount(
            assignment,
            weights=resources[:, d],
            minlength=len(fixed)
        )

    return loads


@njit(cache=True)
def _joint_migration_pass(
    order,
    assignment,
    moved,
    cpu,
    resources,
    cpu_load,
    loads,
    limit,
    budget
):

    m = len(limit)
    dimensions = resources.shape[1]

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

        best_target = -1
        best_gain = 0.0

        for target in range(m):

            if target == source:
                continue

            if (
                cpu_load[target] + cpu[i]
                > limit[target] + EPS
            ):
                continue

            gain = 0.0

            for d in range(dimensions):

                v = resources[i, d]

                gain += 2.0 * v * (
                    loads[source, d]
                    - loads[target, d]
                    - v
                )

            if gain > best_gain + EPS:

                best_gain = gain
                best_target = target

        if best_target == -1:
            continue

        assignment[i] = best_target
        moved[i] = True

        cpu_load[source] -= cpu[i]
        cpu_load[best_target] += cpu[i]

        for d in range(dimensions):

            loads[source, d] -= resources[i, d]

            loads[best_target, d] += (
                resources[i, d]
            )

        accepted += 1
        improvement += best_gain

    return accepted, improvement, examined


def optimize_joint_migrations(
    instance,
    weights,
    budgets,
    batch_size=256,
    verbose=True,
    priority_method="gain",
    seed=42
):

    # -----------------------------------------
    # Input validation
    # -----------------------------------------

    budgets = sorted(
        set(int(k) for k in budgets)
    )

    if any(k < 0 or k > instance.n for k in budgets):
        raise ValueError("Invalid budget")

    if batch_size <= 0:
        raise ValueError("Invalid batch size")

    if priority_method not in {
        "gain",
        "random",
        "cpu",
        "norm"
    }:
        raise ValueError(
            f"Unknown priority: {priority_method}"
        )

    rng = np.random.default_rng(seed)

    # -----------------------------------------
    # Resource initialization
    # -----------------------------------------

    resources, fixed = build_resources(
        instance,
        weights
    )

    assignment = instance.historical.copy()

    initial = evaluate_joint(
        instance,
        assignment,
        weights
    )

    if not initial["feasible"]:
        raise ValueError(
            "Historical placement must be feasible"
        )

    moved = np.zeros(
        instance.n,
        dtype=np.bool_
    )

    cpu_load = (
        instance.fixed_cpu
        + np.bincount(
            assignment,
            weights=instance.cpu,
            minlength=instance.m
        )
    )

    loads = calculate_resource_loads(
        assignment,
        resources,
        fixed
    )

    limit = instance.rho * instance.capacity

    previous_objective = float(
        np.sum(loads ** 2)
    )

    total_moves = 0
    total_examined = 0

    exhausted = False
    checkpoints = []

    # Static priorities can be calculated once.
    if priority_method == "cpu":

        static_priority = instance.cpu.copy()

    elif priority_method == "norm":

        static_priority = np.linalg.norm(
            resources,
            axis=1
        )

    else:

        static_priority = None

    # -----------------------------------------
    # Incremental migration-budget sweep
    # -----------------------------------------

    for budget in budgets:

        while total_moves < budget and not exhausted:

            # ---------------------------------
            # Workload priority selection
            # ---------------------------------

            if priority_method == "gain":

                # Upper bound on possible
                # relocation gain.
                priority = 2.0 * np.sum(
                    resources * (
                        loads[assignment] - resources
                    ),
                    axis=1
                )

            elif priority_method == "random":

                # Refresh random ordering
                # before every migration batch.
                priority = rng.random(instance.n)

            elif priority_method in {"cpu", "norm"}:

                priority = static_priority.copy()

            else:

                raise ValueError(
                    f"Unknown priority: {priority_method}"
                )

            # Previously migrated workloads
            # must not be migrated again.
            priority[moved] = -np.inf

            order = np.argsort(
                -priority,
                kind="stable"
            ).astype(np.int64)

            # ---------------------------------
            # Execute migration batch
            # ---------------------------------

            accepted, gain, examined = (
                _joint_migration_pass(
                    order,
                    assignment,
                    moved,
                    instance.cpu,
                    resources,
                    cpu_load,
                    loads,
                    limit,
                    min(
                        batch_size,
                        budget - total_moves
                    )
                )
            )

            total_moves += accepted
            total_examined += examined

            # ---------------------------------
            # Recompute resource loads
            # ---------------------------------

            # Prevent accumulated floating-point
            # errors from incremental updates.
            loads = calculate_resource_loads(
                assignment,
                resources,
                fixed
            )

            cpu_load = (
                instance.fixed_cpu
                + np.bincount(
                    assignment,
                    weights=instance.cpu,
                    minlength=instance.m
                )
            )

            current_objective = float(
                np.sum(loads ** 2)
            )

            # ---------------------------------
            # Correctness checks
            # ---------------------------------

            # CPU capacity constraints.
            assert np.all(
                cpu_load <= limit + EPS
            )

            # Analytical gain must agree with
            # the actual objective reduction.
            assert np.isclose(
                previous_objective
                - current_objective,
                gain,
                rtol=1e-6,
                atol=1e-6
            )

            # Every accepted migration must
            # improve the joint objective.
            assert (
                current_objective
                <= previous_objective + 1e-6
            )

            previous_objective = current_objective

            # No improving relocation remains
            # among the unmoved workloads.
            if accepted == 0:
                exhausted = True

        # -------------------------------------
        # Evaluate budget checkpoint
        # -------------------------------------

        metrics = evaluate_joint(
            instance,
            assignment,
            weights
        )

        assert metrics["feasible"]

        assert metrics["migrations"] == total_moves

        assert total_moves <= budget

        # Internal scaled objective must agree
        # with the external joint objective.
        assert np.isclose(
            previous_objective / instance.m,
            metrics["joint_objective"]
        )

        record = {
            **metrics,

            "budget": budget,

            "migration_pct":
                100.0 * total_moves / instance.n,

            "pressure_reduction_pct":
                100.0 * (
                    1 - metrics["objective"]
                    / initial["objective"]
                ),

            "joint_reduction_pct":
                100.0 * (
                    1 - metrics["joint_objective"]
                    / initial["joint_objective"]
                ),

            "examined": total_examined,

            "exhausted": exhausted
        }

        checkpoints.append((
            record,
            assignment.copy()
        ))

        if verbose:

            print(
                f"Budget={budget:6d} | "
                f"Moves={total_moves:6d} | "
                f"CPU std="
                f"{metrics['cpu_std_pct']:.3f} | "
                f"Pressure reduction="
                f"{record['pressure_reduction_pct']:.3f}% | "
                f"Joint gap="
                f"{metrics['joint_gap_pct']:.3f}%",
                flush=True
            )

    return checkpoints

