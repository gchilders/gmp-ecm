#!/bin/bash
# gpu_dev/check_products.sh [CELLS...] -- the GPU polynomial stage 2 against
# the CPU's: "Product of G(f_i)" (-v -v -v) of the first curves of the
# bench's resume files, for -gpu (GPU stage 2) and -cpustage2 (GMP-ECM's
# stage 2 on the CPU), which must be identical.
#
# A cell is SIZE:B1:CURVES (default: every bench size at 3e6 and 11e6 with
# 4 curves, 155/200/300 digits at 110e6 with 2).  The resume files come
# from gpu_dev/bench/work (bench.py's s1 save, rebased to B1).  The GPU runs
# take the lock in gpu_dev/bench/.gpu.lock when LOCK is set (a path).
set -e
cd "$(dirname "$0")/.."
ECM=${ECM:-./ecm}
# EXTRA: more ecm options for both runs (e.g. "-dickson 3")
EXTRA=${EXTRA:-}
W=gpu_dev/bench/work
cells="$*"
[ -z "$cells" ] && cells="60:3e6:4 100:3e6:4 155:3e6:4 200:3e6:4 250:3e6:4 270:3e6:4 300:3e6:4 60:11e6:4 100:11e6:4 155:11e6:4 200:11e6:4 250:11e6:4 270:11e6:4 300:11e6:4 155:110e6:2 200:110e6:2 300:110e6:2"
rc=0
tmp=$(mktemp -d)
for c in $cells; do
  IFS=: read d b1 n <<< "$c"
  B1=$(python3 -c "print(int(float('$b1')))")
  f=$tmp/c$d.$B1.save
  python3 -c "
import sys; sys.path.insert(0, 'gpu_dev/bench'); import bench, rebase_save
src = bench.s1_save($d)
with open(src) as fi, open('$f', 'w') as fo:
    for i, line in zip(range($n), fi):
        fo.write(rebase_save.rebase(line, $B1))
"
  if [ -n "$LOCK" ]; then
    flock "$LOCK" $ECM -gpu $EXTRA -v -v -v -resume $f $B1 | grep "Product of G" > $tmp/g || true
  else
    $ECM -gpu $EXTRA -v -v -v -resume $f $B1 | grep "Product of G" > $tmp/g || true
  fi
  $ECM -cpustage2 $EXTRA -v -v -v -v -resume $f $B1 | grep "Product of G" > $tmp/c || true
  if [ "$(grep -c . $tmp/g)" = "$n" ] && cmp -s $tmp/g $tmp/c; then
    echo "ok   c$d B1=$b1 ($n curves)"
  else
    echo "FAIL c$d B1=$b1: GPU $(grep -c . $tmp/g) values, CPU $(grep -c . $tmp/c)"
    rc=1
  fi
done
rm -rf $tmp
[ $rc = 0 ] && echo "check_products: PASS" || echo "check_products: FAIL"
exit $rc
