#!/bin/bash
# run.sh -- reproduce the gpu_dev/curves study (CPU only).
#   ./run.sh            everything: setup, checks, data (parts A, B), analysis
#   ./run.sh analyse    only the analysis of existing raw data
# Needs: gp (PARI/GP >= 2.15; 2.17.1 used), python3 (numpy), cc, the built
# ../../.libs/libecm.a and ../../ecm.  Scratch: ../bench/work/curves.
# Seeds are fixed (sample j of class c uses setrand(code(c)*10^9 + j)), so a
# rerun reproduces the same primes, curves and group orders.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
W=$ROOT/gpu_dev/bench/work/curves
JOBS=${JOBS:-16}
# sample counts per class (part A: bits, all 16 families; part B: digits, 13)
NA=${NA:-200000}; NA60=${NA60:-100000}
NB20=${NB20:-250000}; NB25=${NB25:-150000}; NB30=${NB30:-120000}
CHUNKS=${CHUNKS:-80}
mkdir -p "$W" "$HERE/results"

setup() {
  # PARI's SEA point counting needs the modular polynomials (seadata):
  # 10x faster ellcard at 66-100 bits.  Installed locally, not system-wide.
  if [ ! -d "$W/paridata/data/seadata" ]; then
    mkdir -p "$W/dl" "$W/paridata"
    curl -sSfL -o "$W/dl/seadata-small.tgz" \
      https://pari.math.u-bordeaux.fr/pub/pari/packages/seadata-small.tgz
    tar -xzf "$W/dl/seadata-small.tgz" -C "$W/paridata"
  fi
  cc -O2 -o "$W/model_prob" "$HERE/model_prob.c" "$ROOT/.libs/libecm.a" \
     -L/usr/local/lib -lgmp -lm
}
GP="gp -q -D datadir=$W/paridata/data"

checks() {
  # reference A, x0 of params 0-3 printed by the CPU binary
  local N; N=$(echo 'print(nextprime(10^115))' | gp -q)
  : > "$W/ecmref.txt"
  for prm in 0 1 2 3; do for s in 7 1234567 4000000001; do
    out=$(echo "$N" | "$ROOT/ecm" -v -v -param $prm -sigma $s 100 2>&1 || true)
    A=$(echo "$out" | grep "^A=" | head -1 | cut -d= -f2)
    X=$(echo "$out" | grep "starting point: x0=" | head -1 | sed 's/.*x0=//')
    echo "[$prm, $s, $N, $A, $X]" >> "$W/ecmref.txt"
  done; done
  (cd "$HERE" && ECMREF=$W/ecmref.txt $GP check.gp < /dev/null 2>&1 \
     | grep -v Warning) | tee "$HERE/results/check.txt"
}

data() {
  local jobs="$W/jobs.txt"; : > "$jobs"
  add() { # class famset n
    local c=$1 fs=$2 n=$3 i
    mkdir -p "$W/raw/$c"
    for ((i = 0; i < CHUNKS; i++)); do
      local j0=$((n * i / CHUNKS)) j1=$((n * (i + 1) / CHUNKS))
      local out="$W/raw/$c/$(printf %03d $i)"
      [ -f "$out.done" ] && continue
      rm -f "$out"
      echo "$c $fs $j0 $j1 $out" >> "$jobs"
    done
  }
  add b30 A "$NA"; add b40 A "$NA"; add b60 A "$NA60"
  add d20 B "$NB20"; add d25 B "$NB25"; add d30 B "$NB30"
  echo "$(wc -l < "$jobs") chunks to run on $JOBS workers"
  cd "$HERE"
  xargs -P "$JOBS" -L 1 sh -c \
    'CLASS=$0 FAMSET=$1 J0=$2 J1=$3 OUT=$4 '"$GP"' worker.gp < /dev/null 2>&1 | grep -v Warning; true' \
    < "$jobs"
}

analyse() {
  python3 "$HERE/analyse.py" "$W" "$HERE/results"
  python3 "$HERE/breakeven.py" "$HERE/results"
}

case "${1:-all}" in
  setup) setup ;;
  checks) checks ;;
  data) data ;;
  analyse) analyse ;;
  all) setup; checks; data; analyse ;;
esac
