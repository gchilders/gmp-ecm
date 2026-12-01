#!/bin/bash
# gpu_dev/check_suite.sh [residues] [planted] [special] [products] [gpuecm]
#   -- correctness gate for GPU-ECM work; exits non-zero on any failure.
#
#  residues  stage-1 residues of -gpu (fixed sigma, B1 = 2e4, several sizes
#            60-300 digits and forced kernel shapes) equal to the CPU's
#            ecm -param 3 residues; the same for -gpu -param 2 and 1,
#            resumed -param 2 / 1 batches, and the -gpu default (no
#            -param: -param 4 curves, random sigma; -param 2 where a
#            forced kernel shape leaves -param 4 out); -param 4 (Edwards)
#            residues against the CPU's, a resumed batch, factors met
#            while making the curves                              (~3 min)
#  planted   planted ~25-digit factors found by -gpu end to end in stage 1,
#            in stage 2 (polynomial) and in stage 2 (-gpubsgs), as
#            recorded in gpu_dev/check/planted.tsv, and for -param 2 / 1
#            in planted_p2.tsv / planted_p1.tsv / planted_p4.tsv, with
#            GMP-ECM's default B2 (GMPECM_GPU_B2=cpu)          (~2 min)
#  special   special-form inputs (N | 2^n -/+ 1, check/special.tsv): the
#            -param 4 stage 1 modulo 2^n -/+ 1 against the generic one
#            (-nobase2) and the CPU, at L_F 4..32, both signs, both fold
#            limbs; the default path's detection and message; a resumed
#            batch; planted factors (check/planted_sp.tsv) in stage 1 and
#            both stage 2s, with GMP-ECM's default B2          (~3 min)
#  products  check_products.sh on a few cells, in its three modes: the
#            -gpu defaults (-param 4, Edwards stage 1, the GPU's own
#            Brent-Suyama degree and B2), -param 2 with the GPU's S and B2,
#            and -param 3 with the CPU's choice of S and GMP-ECM's default
#            B2 (the original ones): GPU stage-2 values equal to the CPU's
#                                                               (~70 s)
#  gpuecm    the repository's test.gpuecm                   (~3 min)
#
# Default: all five (~8 min).  ECM=path overrides the binary (./ecm).
# GPU_LOCK=FILE: every GPU run holds flock FILE (a GPU shared with other
# jobs), test.gpuecm as a whole.
set -e
cd "$(dirname "$0")/.."
ECM=${ECM:-./ecm}
export ECM
what="$*"
[ -z "$what" ] && what="residues planted special products gpuecm"
rc=0
py=""
for w in $what; do
  case $w in
    residues|planted|special) py="$py $w" ;;
    gpuecm|products) ;;
    *) echo "unknown part $w" >&2; exit 2 ;;
  esac
done
if [ -n "$py" ]; then
  python3 gpu_dev/check/check.py $py || rc=1
fi
case " $what " in
  *" products "*)
    t0=$(date +%s)
    if LOCK=$GPU_LOCK MODES="new p2 old" gpu_dev/check_products.sh \
         60:3e6:4 155:3e6:2 300:11e6:2 > gpu_dev/bench/work/products.log 2>&1
    then
      echo "ok   check_products -param 4 (default), 2 and 3, 3 cells ($(( $(date +%s) - t0 )) s)"
    else
      echo "FAIL check_products (log: gpu_dev/bench/work/products.log)"
      rc=1
    fi ;;
esac
case " $what " in
  *" gpuecm "*)
    t0=$(date +%s)
    lock=""
    [ -n "$GPU_LOCK" ] && lock="flock $GPU_LOCK"
    if $lock ./test.gpuecm "$ECM" > gpu_dev/bench/work/test.gpuecm.log 2>&1; then
      echo "ok   test.gpuecm ($(( $(date +%s) - t0 )) s)"
    else
      echo "FAIL test.gpuecm (log: gpu_dev/bench/work/test.gpuecm.log)"
      rc=1
    fi ;;
esac
[ $rc = 0 ] && echo "check_suite: PASS" || echo "check_suite: FAIL"
exit $rc
