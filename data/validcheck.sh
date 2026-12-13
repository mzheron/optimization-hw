tar -xOzf machine_usage.tar.gz machine_usage.csv |
awk -F',' '
$5 != "" && $6 != "" {
    n++

    bw = $5 + 0
    mpki = $6 + 0

    if (n == 1 || bw < bw_min) bw_min = bw
    if (n == 1 || bw > bw_max) bw_max = bw

    if (n == 1 || mpki < mpki_min) mpki_min = mpki
    if (n == 1 || mpki > mpki_max) mpki_max = mpki

    if (bw < 0 || bw > 100) invalid_bw++
    if (mpki < 0) invalid_mpki++

    if (bw == 0) zero_bw++
    if (mpki == 0) zero_mpki++
}
END {
    print "Bandwidth min:", bw_min
    print "Bandwidth max:", bw_max
    print "MPKI min:", mpki_min
    print "MPKI max:", mpki_max

    print "Invalid bandwidth:", invalid_bw + 0
    print "Negative MPKI:", invalid_mpki + 0

    print "Zero bandwidth:", zero_bw + 0
    print "Zero MPKI:", zero_mpki + 0
}'
