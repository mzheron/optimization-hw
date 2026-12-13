import numpy as np

from .dataset import load_instance
from .objective import evaluate


HOURS = [162, 168, 180, 186]
RHOS = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]


for hour in HOURS:

    instance = load_instance(
        hour=hour,
        rho=1.0,
        pressure_model="miss_rate"
    )

    print(f"\n{'=' * 60}")
    print(f"SNAPSHOT {hour}")
    print(f"{'=' * 60}")

    print("Movable workloads:", instance.n)
    print("Fixed workloads:", instance.fixed_count)
    print("Machines:", instance.m)

    print(
        "Total CPU capacity:",
        instance.capacity.sum()
    )

    print(
        "Total requested CPU:",
        instance.total_requested_cpu
    )

    print(
        "Fixed requested CPU:",
        instance.fixed_cpu.sum()
    )

    print(
        "Movable requested CPU:",
        instance.cpu.sum()
    )

    print(
        "Largest workload:",
        instance.cpu.max()
    )

    print(
        "Maximum fixed host load:",
        instance.fixed_cpu.max()
    )

    print("Cache normalization:", instance.cache_scale)
    print("Bandwidth normalization:", instance.bandwidth_scale)

    print("\nHISTORICAL PLACEMENT")
    print("-" * 60)

    metrics = evaluate(
        instance,
        instance.historical,
        alpha=0.5
    )

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:25s}: {value:.6f}")
        else:
            print(f"{key:25s}: {value}")

    print("\nOVERSUBSCRIPTION FEASIBILITY")
    print("-" * 60)

    print(
        f"{'rho':>5} "
        f"{'fixed_bad':>10} "
        f"{'global_ok':>10} "
        f"{'largest_ok':>11} "
        f"{'hist_bad':>10} "
        f"{'hist_ok':>9}"
    )

    for rho in RHOS:
        instance.rho = rho

        residual = instance.available_capacity

        fixed_bad = np.count_nonzero(
            residual < -1e-8
        )

        global_ok = (
            residual.sum() >= instance.cpu.sum()
        )

        largest_ok = (
            residual.max() >= instance.cpu.max()
        )

        metrics = evaluate(
            instance,
            instance.historical
        )

        print(
            f"{rho:5.2f} "
            f"{fixed_bad:10d} "
            f"{str(global_ok):>10s} "
            f"{str(largest_ok):>11s} "
            f"{metrics['violating_hosts']:10d} "
            f"{str(metrics['feasible']):>9s}"
        )
