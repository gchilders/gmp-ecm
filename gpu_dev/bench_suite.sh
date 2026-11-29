#!/bin/bash
# gpu_dev/bench_suite.sh [LABEL] -- GPU-ECM performance benchmark.
#
#   QUICK=1 gpu_dev/bench_suite.sh try1     ~3 min: 155/200/300 digits,
#                                           stage 2 measured once
#   gpu_dev/bench_suite.sh baseline         full: 7 sizes x 5 B1 levels,
#                                           medians of 3 (~15 min)
#   gpu_dev/bench/compare.py results/A.tsv results/B.tsv
#
# Writes gpu_dev/bench/results/LABEL.tsv (per-cell estimates, headline in
# the first line) and LABEL.json (raw measurements), and prints a table.
# Environment: ECM (binary, default ./ecm of the repo), SIZES, LEVELS,
# REPS, S2REPS.  Method: see gpu_dev/bench/bench.py and gpu_dev/PERF_LOG.md.
# Never run two GPU jobs at once: the timings must be clean.
set -e
cd "$(dirname "$0")/bench"
if pgrep -x ecm > /dev/null; then
  echo "bench_suite: another ecm process is running; refusing (GPU timings)" >&2
  exit 1
fi
exec python3 bench.py "${1:-run}"
