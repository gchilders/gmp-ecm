#!/bin/bash
# End-to-end checks on inputs N | 2^n +- 1 (base-2 modular reduction), with
# a known 15-22 digit factor p (from base2_inputs.gp).  4 processes.
cd "$(dirname "$0")"
S=${WORK_ROOT:-/tmp/e2e_base2}
run() {
  L=$(awk -v n=$1 -v s=$6 -v d=$2 '$1==n && $2==s && length($3)==d' e2e_out/base2_inputs.txt | head -1)
  P=$(echo $L | cut -d' ' -f3)
  N=$(echo $L | cut -d' ' -f4)
  NGIVEN=$N PGIVEN=$P WORK=$S/b2_$1 timeout 5000 python3 e2e_eds.py $2 $3 $4 $5 1000 0 auto,210,2310,30030 \
    > e2e_out/base2_n$1_p$2.out 2>&1
}
run 195 15 2000 1e6 3000 -1 &
run 172 17 4000 3e6 4000 1 &
run 183 18 5000 5e6 4000 1 &
run 209 22 20000 4e7 6000 1 &
wait
