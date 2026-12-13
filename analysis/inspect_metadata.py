import pandas as pd

machines = pd.read_csv(
    "data/machine_meta.csv",
    header=None,
    names=[
        "machine_id",
        "timestamp",
        "failure_domain_1",
        "failure_domain_2",
        "cpu_num",
        "mem_size",
        "status"
    ]
)

containers = pd.read_csv(
    "data/container_meta.csv",
    header=None,
    names=[
        "container_id",
        "machine_id",
        "timestamp",
        "app_du",
        "status",
        "cpu_request",
        "cpu_limit",
        "mem_size"
    ]
)

print("Unique machines:", machines.machine_id.nunique())
print("Unique containers:", containers.container_id.nunique())
print("Unique applications:", containers.app_du.nunique())

print("\nMachine statuses:")
print(machines.status.value_counts())

print("\nContainer statuses:")
print(containers.status.value_counts())

print("\nMachine CPU configurations:")
print(
    machines.drop_duplicates("machine_id")
    .cpu_num.value_counts()
)

print("\nContainer CPU requests (cores):")
print(
    (containers.drop_duplicates("container_id")
    .cpu_request / 100).describe()
)

print("\nContainers associated with multiple machines:")
print(
    (containers.groupby("container_id")
    .machine_id.nunique() > 1).sum()
)


def snapshot(df, id_column, t):
    return (
        df[df.timestamp <= t]
        .sort_values("timestamp")
        .drop_duplicates(id_column, keep="last")
    )


t = 0

active_machines = snapshot(machines, "machine_id", t)
active_machines = active_machines[
    active_machines.status == "USING"
]

active_containers = snapshot(containers, "container_id", t)
active_containers = active_containers[
    active_containers.status == "started"
].copy()

active_containers["cpu_cores"] = (
    active_containers.cpu_request / 100
)

capacity = active_machines.cpu_num.sum()
requested = active_containers.cpu_cores.sum()

print("\n===== CLUSTER SNAPSHOT =====")
print("Timestamp:", t)
print("Active machines:", len(active_machines))
print("Active containers:", len(active_containers))
print("Occupied machines:", active_containers.machine_id.nunique())
print("CPU capacity:", capacity)
print("Requested CPU cores:", requested)
print("CPU allocation (%):", 100 * requested / capacity)


placement = active_containers.groupby("machine_id").agg(
    containers=("container_id", "count"),
    requested_cpu=("cpu_cores", "sum"),
    requested_mem=("mem_size", "sum")
)

placement = active_machines[
    ["machine_id", "cpu_num", "mem_size"]
].merge(
    placement,
    on="machine_id",
    how="left"
).fillna(0)

placement["cpu_allocation"] = (
    placement.requested_cpu / placement.cpu_num
)

print("\nContainers per machine:")
print(placement.containers.describe())

print("\nCPU allocation per machine:")
print(placement.cpu_allocation.describe())

print("\nMachines exceeding CPU capacity:")
print((placement.cpu_allocation > 1).sum())

print("\nContainers on unavailable machines:")
print(
    (~active_containers.machine_id.isin(
        active_machines.machine_id
    )).sum()
)


unavailable = active_containers[
    ~active_containers.machine_id.isin(
        active_machines.machine_id
    )
]

missing_ids = unavailable.machine_id.unique()

missing_meta = machines[
    machines.machine_id.isin(missing_ids)
]

print("\n===== MISSING MACHINES =====")

print("Missing machine count:", len(missing_ids))

print("\nFirst recorded timestamps:")
print(
    missing_meta.groupby("machine_id")
    .timestamp.min().describe()
)

print("\nStatuses:")
print(missing_meta.status.value_counts())

print("\nMissing machines' metadata:")
print(missing_meta.head(15).to_string(index=False))

print("\nCPU requests on missing machines:")
print(unavailable.cpu_cores.sum())

print("\nCorrected CPU allocation:")
print(100 * placement.requested_cpu.sum() / capacity)


print("\n===== TEMPORAL ANALYSIS =====")

for hour in range(0, 192, 6):
    t = hour * 3600

    m = snapshot(machines, "machine_id", t)
    m = m[m.status == "USING"]

    c = snapshot(containers, "container_id", t)
    c = c[c.status == "started"]

    valid = c[c.machine_id.isin(m.machine_id)]

    capacity = m.cpu_num.sum()
    requested = valid.cpu_request.sum() / 100

    allocation = valid.groupby(
        "machine_id"
    ).cpu_request.sum() / 100

    over = (allocation > 96).sum()

    print(
        f"Hour {hour:3d} | "
        f"Machines: {len(m):4d} | "
        f"Containers: {len(valid):5d} | "
        f"Allocation: {100 * requested / capacity:6.2f}% | "
        f"Oversubscribed: {over:4d} | "
        f"Missing: {len(c) - len(valid):4d}"
    )
