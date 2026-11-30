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
#
# MODES (default "new p2 old"): each cell is checked in each mode
#   new  the -gpu defaults: -param 4 curves (Edwards stage 1 on the GPU;
#        bench.py's sigma 4:1000 save, the Montgomery x of the Edwards
#        result) and the GPU's own default Brent-Suyama degree S; the CPU
#        run is given the S that the GPU run printed and takes the residues
#        as Montgomery curves (ecm.c's -param 4).  "edw" is the same mode.
#   p2   the -gpu defaults before -param 4 (an explicit -param 2 now):
#        -param 2 curves (sigma 2:1000) and the GPU's own S, as "new"
#   old  the defaults before those: -param 3 curves (sigma 3:1000) and the
#        CPU's choice of S (choose_S); the GPU run is given the S that the
#        CPU run printed
# EXTRA: more ecm options for both runs (e.g. "-dickson 3"); an S given
# there is used by both runs in either mode.
set -e
cd "$(dirname "$0")/.."
ECM=${ECM:-./ecm}
EXTRA=${EXTRA:-}
MODES=${MODES:-new p2 old}
W=gpu_dev/bench/work
cells="$*"
[ -z "$cells" ] && cells="60:3e6:4 100:3e6:4 155:3e6:4 200:3e6:4 250:3e6:4 270:3e6:4 300:3e6:4 60:11e6:4 100:11e6:4 155:11e6:4 200:11e6:4 250:11e6:4 270:11e6:4 300:11e6:4 155:110e6:2 200:110e6:2 300:110e6:2"
lock=""
[ -n "$LOCK" ] && lock="flock $LOCK"
# the S an ecm -v run printed ("polynomial x^n" / "Dickson(n)") as a flag
sflag () {
  sed -n -e 's/.*Using B1=.*polynomial x^\([0-9]*\).*/-power \1/p' \
         -e 's/.*Using B1=.*polynomial Dickson(\([0-9]*\)).*/-dickson \1/p' \
         "$1" | head -n 1
}
rc=0
tmp=$(mktemp -d)
for mode in $MODES; do
  case $mode in
    new|edw) param=4 ;;
    p2) param=2 ;;
    old) param=3 ;;
    *) echo "unknown mode $mode" >&2; exit 2 ;;
  esac
  case " $EXTRA " in
    *" -power "*|*" -dickson "*) given=1 ;;
    *) given="" ;;
  esac
  for c in $cells; do
    IFS=: read d b1 n <<< "$c"
    B1=$(python3 -c "print(int(float('$b1')))")
    f=$tmp/c$d.$B1.p$param.save
    PARAM=$param python3 -c "
import sys; sys.path.insert(0, 'gpu_dev/bench'); import bench, rebase_save
src = bench.s1_save($d)
with open(src) as fi, open('$f', 'w') as fo:
    for i, line in zip(range($n), fi):
        fo.write(rebase_save.rebase(line, $B1))
"
    if [ "$mode" != old ] || [ -n "$given" ]; then
      $lock $ECM -gpu $EXTRA -v -v -v -resume $f $B1 > $tmp/gout || true
      s=""
      [ -z "$given" ] && s=$(sflag $tmp/gout)
      $ECM -cpustage2 $EXTRA $s -v -v -v -v -resume $f $B1 > $tmp/cout || true
    else
      $ECM -cpustage2 $EXTRA -v -v -v -v -resume $f $B1 > $tmp/cout || true
      s=$(sflag $tmp/cout)
      $lock $ECM -gpu $EXTRA $s -v -v -v -resume $f $B1 > $tmp/gout || true
    fi
    grep "Product of G" $tmp/gout > $tmp/g || true
    grep "Product of G" $tmp/cout > $tmp/c || true
    gp=$(grep -c "sigma=$param:" $tmp/gout || true)
    if [ "$(grep -c . $tmp/g)" = "$n" ] && cmp -s $tmp/g $tmp/c \
       && [ "$gp" -ge 1 ] && { [ -n "$given" ] || [ -n "$s" ]; }; then
      echo "ok   $mode c$d B1=$b1 ($n curves, -param $param ${s:-$EXTRA})"
    else
      echo "FAIL $mode c$d B1=$b1: GPU $(grep -c . $tmp/g) values, CPU $(grep -c . $tmp/c) (S flag '$s')"
      rc=1
    fi
  done
done
rm -rf $tmp
[ $rc = 0 ] && echo "check_products: PASS" || echo "check_products: FAIL"
exit $rc
