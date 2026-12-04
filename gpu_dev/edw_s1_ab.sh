#!/bin/sh
# gpu_dev/edw_s1_ab.sh OLD NEW [B1]: stage-1 GPU time of two ecm binaries,
# -param 2 and -param 3 (PARAMS="4 2 3": also -param 4), c200 and c300,
# 3 runs each, interleaved (each run holds the GPU lock); prints the
# medians and NEW/OLD.
cd "$(dirname "$0")/.."
OLD=$1; NEW=$2; B1=${3:-50000}
LOCK=/home/harryw/gmp-ecm/gpu_dev/bench/.gpu.lock
for n in c200 c300; do
  for p in ${PARAMS:-2 3}; do
    for b in OLD NEW; do eval "t_$b=''"; done
    for r in 1 2 3; do
      for b in OLD NEW; do
        eval "bin=\$$b"
        ms=$(flock $LOCK $bin -gpu -v -sigma $p:1000 $B1 0 < gpu_dev/bench/$n 2>&1 \
             | sed -n 's/.*Step 1 took [0-9]*ms of CPU time \/ \([0-9]*\)ms of GPU time.*/\1/p')
        eval "t_$b=\"\$t_$b $ms\""
      done
    done
    mo=$(echo $t_OLD | tr ' ' '\n' | sort -n | sed -n 2p)
    mn=$(echo $t_NEW | tr ' ' '\n' | sort -n | sed -n 2p)
    echo "$n -param $p B1=$B1: old [$t_OLD ] median $mo ms, new [$t_NEW ] median $mn ms, new/old $(echo "scale=4; $mn / $mo" | bc)"
  done
done
