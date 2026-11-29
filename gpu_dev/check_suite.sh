#!/bin/bash
# gpu_dev/check_suite.sh [residues] [planted] [gpuecm]
#   -- correctness gate for GPU-ECM work; exits non-zero on any failure.
#
#  residues  stage-1 residues of -gpu (fixed sigma, B1 = 2e4, several sizes
#            60-300 digits and forced kernel shapes) equal to the CPU's
#            ecm -param 3 residues; the same for -gpu -param 2 and 1,
#            and resumed -param 2 / 1 batches                     (~2 min)
#  planted   planted ~25-digit factors found by -gpu end to end in stage 1,
#            in stage 2 (polynomial) and in stage 2 (-gpubsgs), as
#            recorded in gpu_dev/check/planted.tsv, and for -param 2 / 1
#            in planted_p2.tsv / planted_p1.tsv                   (~1.5 min)
#  gpuecm    the repository's test.gpuecm                     (~25 s)
#
# Default: all three (~4 min).  ECM=path overrides the binary (./ecm).
# GPU_LOCK=FILE: every GPU run holds flock FILE (a GPU shared with other
# jobs), test.gpuecm as a whole.
set -e
cd "$(dirname "$0")/.."
ECM=${ECM:-./ecm}
export ECM
what="$*"
[ -z "$what" ] && what="residues planted gpuecm"
rc=0
py=""
for w in $what; do
  case $w in
    residues|planted) py="$py $w" ;;
    gpuecm) ;;
    *) echo "unknown part $w" >&2; exit 2 ;;
  esac
done
if [ -n "$py" ]; then
  python3 gpu_dev/check/check.py $py || rc=1
fi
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
