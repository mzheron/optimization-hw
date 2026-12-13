tar -xOzf machine_usage.tar.gz machine_usage.csv |
awk -F',' '
{
    hour = int($2 / 3600)

    total[hour]++

    if ($5 != "" && $6 != "") {
        valid[hour]++
    }
}
END {
    print "Hour,Total,Available,Coverage"

    for (h in total) {
        printf "%d,%d,%d,%.2f\n",
            h, total[h], valid[h],
            100 * valid[h] / total[h]
    }
}' | sort -t, -k1,1n > machine_coverage.csv
