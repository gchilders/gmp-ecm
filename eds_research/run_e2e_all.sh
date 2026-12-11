#!/bin/bash
# Re-run the author's whole end-to-end set (results.md section 2b) with the
# current binary; 2 groups in parallel, then the base-2 set (PARI orders cached in $WORK_ROOT).
cd "$(dirname "$0")"
S=${WORK_ROOT:-/tmp/e2e_all}
O=${OUT:-e2e_out}
mkdir -p $O
( WORK=$S/a python3 e2e_eds.py 15 2000 1e6 3000 5000 0 auto,30,210,2310,30030 > $O/p15.out 2>&1
  WORK=$S/d python3 e2e_eds.py 18 5000 5e6 4000 1000 1 auto,210,2310,30030 > $O/p18x2.out 2>&1
  WORK=$S/c python3 e2e_eds.py 25 50000 5e7 8000 1000 0 auto,2310,30030,39270,510510 > $O/p25.out 2>&1 ) &
( WORK=$S/b python3 e2e_eds.py 20 10000 2e7 6000 1000 0 auto,210,2310,30030,510510 > $O/p20.out 2>&1
  WORK=$S/p30 python3 e2e_eds.py 30 250000 1e9 12000 1000 0 auto,30030,510510 > $O/p30.out 2>&1
  ECM=${ECM_OMP:-../ecm} OMP_NUM_THREADS=2 WORK=$S/b python3 e2e_eds.py 20 10000 2e7 6000 1000 0 auto,510510,170170,30030 > $O/p20_omp.out 2>&1 ) &
wait
WORK_ROOT=$S bash run_e2e_base2.sh      # 4 processes, after the others
