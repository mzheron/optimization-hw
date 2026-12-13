tar -xOzf machine_usage.tar.gz machine_usage.csv |
awk -F',' '
{
    total++

    if ($5 != "") bandwidth++
    if ($6 != "") mpki++
    if ($5 != "" && $6 != "") both++

    machines[$1] = 1

    if ($5 != "") bw_machines[$1] = 1
    if ($6 != "") mpki_machines[$1] = 1

    if (total % 10000000 == 0)
        printf "Processed %d rows\n", total > "/dev/stderr"
}
END {
    printf "Total records: %d\n", total
    printf "Bandwidth records: %d (%.2f%%)\n", bandwidth, 100*bandwidth/total
    printf "MPKI records: %d (%.2f%%)\n", mpki, 100*mpki/total
    printf "Both available: %d (%.2f%%)\n", both, 100*both/total

    printf "Unique machines: %d\n", length(machines)
    printf "Machines with bandwidth: %d\n", length(bw_machines)
    printf "Machines with MPKI: %d\n", length(mpki_machines)
}'
