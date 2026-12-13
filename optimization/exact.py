import numpy as np

from time import perf_counter
from pyscipopt import Model, quicksum

from .joint_migration import build_resources
from .joint import evaluate_joint


def solve_exact(
    instance,
    weights,
    budget=None,
    time_limit=60.0,
    initial_assignment=None,
    verbose=False
):

    resources, fixed = build_resources(
        instance,
        weights
    )

    n = instance.n
    m = instance.m
    dimensions = resources.shape[1]

    model = Model("joint_placement")

    if not verbose:
        model.hideOutput()

    model.setRealParam(
        "limits/time",
        float(time_limit)
    )

    model.setIntParam(
        "parallel/maxnthreads",
        1
    )

    # Binary assignment variables.
    x = {
        (i, j): model.addVar(
            vtype="B",
            name=f"x_{i}_{j}"
        )
        for i in range(n)
        for j in range(m)
    }

    # Each workload must be assigned once.
    for i in range(n):

        model.addCons(
            quicksum(
                x[i, j]
                for j in range(m)
            ) == 1
        )

    # CPU capacity constraints.
    for j in range(m):

        model.addCons(
            quicksum(
                float(instance.cpu[i])
                * x[i, j]
                for i in range(n)
            )
            + float(instance.fixed_cpu[j])
            <= float(
                instance.rho
                * instance.capacity[j]
            )
        )

    # Optional migration budget.
    if budget is not None:

        if not 0 <= budget <= n:
            raise ValueError("Invalid budget")

        model.addCons(
            quicksum(
                x[i, int(instance.historical[i])]
                for i in range(n)
            ) >= n - int(budget)
        )

    # Explicit continuous load variables.
    loads = {}

    for j in range(m):

        for d in range(dimensions):

            loads[j, d] = model.addVar(
                vtype="C",
                lb=0.0,
                name=f"load_{j}_{d}"
            )

            model.addCons(
                loads[j, d]
                ==
                float(fixed[j, d])
                + quicksum(
                    float(resources[i, d])
                    * x[i, j]
                    for i in range(n)
                )
            )

    # Quadratic epigraph formulation.
    z = model.addVar(
        vtype="C",
        lb=1.0,
        name="objective"
    )

    model.addCons(
        quicksum(
            loads[j, d] * loads[j, d]
            for j in range(m)
            for d in range(dimensions)
        ) <= m * z
    )

    model.setObjective(z, "minimize")

    # Optional heuristic warm start.
    if initial_assignment is not None:

        initial_assignment = np.asarray(
            initial_assignment,
            dtype=np.int64
        )

        metrics = evaluate_joint(
            instance,
            initial_assignment,
            weights
        )

        if not metrics["feasible"]:
            raise ValueError(
                "Infeasible warm start"
            )

        if (
            budget is not None
            and metrics["migrations"] > budget
        ):
            raise ValueError(
                "Warm start exceeds budget"
            )

        solution = model.createSol()

        for i in range(n):

            for j in range(m):

                model.setSolVal(
                    solution,
                    x[i, j],
                    float(
                        initial_assignment[i] == j
                    )
                )

        initial_loads = fixed.copy()

        for i in range(n):

            initial_loads[
                initial_assignment[i]
            ] += resources[i]

        for j in range(m):

            for d in range(dimensions):

                model.setSolVal(
                    solution,
                    loads[j, d],
                    float(initial_loads[j, d])
                )

        model.setSolVal(
            solution,
            z,
            float(
                np.sum(initial_loads ** 2) / m
            )
        )

        model.addSol(solution)

    start = perf_counter()

    model.optimize()

    runtime = perf_counter() - start

    status = str(model.getStatus())

    result = {
        "status": status,
        "proven_optimal": status == "optimal",
        "runtime_sec": runtime,
        "nodes": model.getNNodes(),
        "dual_bound": float(
            model.getDualbound()
        ),
        "has_solution": model.getNSols() > 0
    }

    if not result["has_solution"]:

        return result, None

    solution = model.getBestSol()

    assignment = np.empty(
        n,
        dtype=np.int64
    )

    for i in range(n):

        assignment[i] = max(
            range(m),
            key=lambda j: model.getSolVal(
                solution,
                x[i, j]
            )
        )

    metrics = evaluate_joint(
        instance,
        assignment,
        weights
    )

    assert metrics["feasible"]

    if budget is not None:

        assert metrics["migrations"] <= budget

    assert np.isclose(
        metrics["joint_objective"],
        model.getObjVal(),
        rtol=1e-5,
        atol=1e-6
    )

    result.update({
        **metrics,
        "solver_objective": float(
            model.getObjVal()
        ),
        "solver_gap": float(
            model.getGap()
        )
    })

    return result, assignment
