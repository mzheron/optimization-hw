set -o pipefail

LC_ALL=C tar -xOzf container_usage.tar.gz container_usage.csv |
LC_ALL=C awk -F',' '
{
    total++

    if (NF != 11) {
        malformed++
        next
    }

    hour = int($3 / 3600)

    hourly_total[hour]++

    if ($1 == "") {
        missing_id++
    } else {
        identified++
        containers[$1] = 1
        hourly_identified[hour]++

        if ($6 != "" && $7 != "" && $8 != "") {
            complete++

            if ($6 >= 0 &&
                $7 >= 0 && $7 <= 100 &&
                $8 >= 0) {

                valid++
                profiled[$1] = 1
                hourly_valid[hour]++

                if ($8 == 0)
                    zero_mpki++

                if ($7 == 0)
                    zero_bw++
            }
        }
    }

    if (total % 50000000 == 0)
        printf "Processed %.0f million rows\n",
            total / 1000000 > "/dev/stderr"
}
END {
    printf "Total records: %.0f\n", total
    printf "Malformed records: %.0f\n", malformed
    printf "Missing container IDs: %.0f\n", missing_id
    printf "Identified records: %.0f\n", identified
    printf "Complete counter records: %.0f\n", complete
    printf "Valid counter records: %.0f\n", valid

    print "Unique containers:", length(containers)
    print "Profiled containers:", length(profiled)

    printf "Zero MPKI records: %.0f\n", zero_mpki
    printf "Zero bandwidth records: %.0f\n", zero_bw

    file = "container_coverage.csv"

    print "Hour,Total,Identified,Valid,Coverage" > file

    for (h in hourly_total) {
        printf "%d,%.0f,%.0f,%.0f,%.2f\n",
            h,
            hourly_total[h],
            hourly_identified[h],
            hourly_valid[h],
            hourly_identified[h] ?
                100 * hourly_valid[h] /hourly_identified[h] : 0 > file
    }

    close(file)
}' | tee container_scan.txt
