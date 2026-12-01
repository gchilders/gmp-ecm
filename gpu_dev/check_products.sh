#!/bin/bash
# gpu_dev/check_products.sh [CELLS...] -- the GPU polynomial stage 2 against
# the CPU's: "Product of G(f_i)" (-v -v -v) of the first curves of the
# bench's resume files, for -gpu (GPU stage 2) and -cpustage2 (GMP-ECM's
# stage 2 on the CPU), which must be identical.
#
# A cell is SIZE:B1:CURVES[:B2] (default: every bench size at 3e6 and 11e6
# with 4 curves, 155/200/300 digits at 110e6 with 2; B2 given: both runs
# take it, e.g. a larger dF than the default B2's).  The resume files come
# from gpu_dev/bench/work (bench.py's s1 save, rebased to B1).  The GPU runs
# take the lock in gpu_dev/bench/.gpu.lock when LOCK is set (a path).
#
# MODES (default "new p2 old"): each cell is checked in each mode
#   new  the -gpu defaults: -param 4 curves (Edwards stage 1 on the GPU;
#        bench.py's sigma 4:1000 save, the Montgomery x of the Edwards
#        result), the GPU's own default Brent-Suyama degree S and its own
#        default B2 (PERF_LOG.md entry I); the CPU run is given the S, the
#        B2 and the -k that the GPU run printed and takes the residues as
#        Montgomery curves (ecm.c's -param 4).  "edw" is the same mode.
#   p2   -param 2 curves (sigma 2:1000) with the GPU's own S and B2, as
#        "new" (the -gpu defaults before -param 4, but for the B2 rule)
#   old  the original defaults: -param 3 curves (sigma 3:1000), the CPU's
#        choice of S (choose_S) and GMP-ECM's default B2; the GPU run is
#        given the S that the CPU run printed and GMPECM_GPU_B2=cpu
#        (GMP-ECM's default B2 instead of the GPU's)
# EXTRA: more ecm options for both runs (e.g. "-dickson 3"); an S given
# there is used by both runs in either mode.  (A -k there makes the GPU
# keep GMP-ECM's default B2, which the CPU run then gets as well.)
# TWIST=t: the GPU runs with GMPECM_RNS_TWIST=t, the twisted transforms of
# gpu_rns.cu forced (NTT primes of order 2^max (lg - t, 8) for transforms
# of 2^lg = 2 dF, the longer ones twisted) where the ordinary ones would
# do; TWIST=0 forbids them (the limit before them).
# BIG=1: instead of the default cells, those that need the twisted
# transforms and fit an 8 GB card (one curve, a B2 for which GMP-ECM
# chooses that dF): 100 digits dF 2^21 (B2 1e14), 250 digits dF 2^20
# (B2 3e13); 300 digits at dF 2^20 needs ~8 GB for one curve.  Also 60
# digits dF 2^21 and 155 digits dF 2^20, which have enough primes (not
# twisted) but use the long transforms' column passes (k_ntt_c6).
# A cell's B2 is given to both runs as it is (no rule, no -k; their dF,
# k, d, d2, i0 must agree); without one the CPU gets the B2 and -k the GPU
# printed (new / p2), and the printed B2 must agree.
set -e
cd "$(dirname "$0")/.."
ECM=${ECM:-./ecm}
EXTRA=${EXTRA:-}
MODES=${MODES:-new p2 old}
W=gpu_dev/bench/work
cells="$*"
[ -z "$cells" ] && [ -n "$BIG" ] && cells="100:110e6:1:1e14 250:110e6:1:3e13 60:110e6:1:1e14 155:110e6:1:3e13"
[ -z "$cells" ] && cells="60:3e6:4 100:3e6:4 155:3e6:4 200:3e6:4 250:3e6:4 270:3e6:4 300:3e6:4 60:11e6:4 100:11e6:4 155:11e6:4 200:11e6:4 250:11e6:4 270:11e6:4 300:11e6:4 155:110e6:2 200:110e6:2 300:110e6:2"
lock=""
[ -n "$LOCK" ] && lock="flock $LOCK"
[ -n "$TWIST" ] && lock="env GMPECM_RNS_TWIST=$TWIST $lock"
# the B2 an ecm -v run printed, and the k of a GPU run ("dF=..., k=...")
b2of () {
  sed -n -e 's/.*Using B1=[0-9-]*, B2=\([0-9]*\),.*/\1/p' "$1" | head -n 1
}
kof () {
  sed -n -e 's/.*dF=[0-9]*, k=\([0-9]*\),.*/\1/p' "$1" | head -n 1
}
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
    IFS=: read d b1 n b2 <<< "$c"
    B1=$(python3 -c "print(int(float('$b1')))")
    B2=""
    [ -n "$b2" ] && B2=$(python3 -c "print(int(float('$b2')))")
    f=$tmp/c$d.$B1.p$param.save
    PARAM=$param python3 -c "
import sys; sys.path.insert(0, 'gpu_dev/bench'); import bench, rebase_save
src = bench.s1_save($d)
with open(src) as fi, open('$f', 'w') as fo:
    for i, line in zip(range($n), fi):
        fo.write(rebase_save.rebase(line, $B1))
"
    if [ "$mode" != old ] || [ -n "$given" ]; then
      $lock $ECM -gpu $EXTRA -v -v -v -resume $f $B1 $B2 > $tmp/gout || true
      s=""
      [ -z "$given" ] && s=$(sflag $tmp/gout)
      b2=$B2
      b2k=""
      if [ -z "$B2" ]; then
        b2=$(b2of $tmp/gout)
        k=$(kof $tmp/gout)
        [ -n "$b2" ] && [ -n "$k" ] && b2k="-k $k"
      fi
      $ECM -cpustage2 $EXTRA $s $b2k -v -v -v -v -resume $f $B1 $b2 > $tmp/cout || true
    else
      $ECM -cpustage2 $EXTRA -v -v -v -v -resume $f $B1 $B2 > $tmp/cout || true
      s=$(sflag $tmp/cout)
      b2k="GMPECM_GPU_B2=cpu"
      $lock env GMPECM_GPU_B2=cpu $ECM -gpu $EXTRA $s -v -v -v -resume $f $B1 $B2 > $tmp/gout || true
    fi
    gb2=$(b2of $tmp/gout)
    cb2=$(b2of $tmp/cout)
    if [ -n "$B2" ]; then
      # a given B2: the GPU prints the end of its k blocks, the CPU the B2
      # as given; the stage-2 parameters ("dF=..., k=..., d=..., d2=...,
      # i0=...") must agree instead
      gb2=$(grep -m 1 "^dF=" $tmp/gout || true)
      cb2=$(grep -m 1 "^dF=" $tmp/cout || true)
    fi
    grep "Product of G" $tmp/gout > $tmp/g || true
    grep "Product of G" $tmp/cout > $tmp/c || true
    gp=$(grep -c "sigma=$param:" $tmp/gout || true)
    if [ "$(grep -c . $tmp/g)" = "$n" ] && cmp -s $tmp/g $tmp/c \
       && [ "$gp" -ge 1 ] && { [ -n "$given" ] || [ -n "$s" ]; } \
       && [ -n "$gb2" ] && [ "$gb2" = "$cb2" ]; then
      tw=$(sed -n 's/.*polynomial continuation, \(dF=[0-9]*\).*(of order \(2^[0-9]*\).*/\1, twisted above \2/p; s/.*polynomial continuation, \(dF=[0-9]*\),.*/\1/p' $tmp/gout | head -n 1)
      echo "ok   $mode c$d B1=$b1 ($n curves, -param $param ${s:-$EXTRA}, B2=$(b2of $tmp/gout) $b2k; $tw)"
    else
      echo "FAIL $mode c$d B1=$b1: GPU $(grep -c . $tmp/g) values, CPU $(grep -c . $tmp/c) (S flag '$s', B2 GPU '$gb2' CPU '$cb2')"
      rc=1
    fi
  done
done
rm -rf $tmp
[ $rc = 0 ] && echo "check_products: PASS" || echo "check_products: FAIL"
exit $rc
