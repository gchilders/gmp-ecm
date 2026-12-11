#!/bin/bash
#SBATCH -p p_gpu_t4
#SBATCH -q q_gpu_t4
#SBATCH --gres=gpu:t4:1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 03:00:00
# E6 measurements for the sizes given (bits: 512 661 1000 2200 4096 8000,
# and 9000 10000 11000 12000 from e6big.txt).
# Lines: S1 (stage 1 per curve), PROB (expected curves), BASE (wall ms of
# a run without stage 2), S2 (bits meth B2 curves stage2-ms wall-ms status).
# Overrides: E6_B1L (B1 list), E6_ML (B2 multipliers of the default),
# E6_TO (timeout of a stage-2 run, s), E6_SRC (build dir under $W).
CPUS=$(scontrol show job -d $SLURM_JOB_ID | grep -o "CPU_IDs=[0-9,-]*" | head -1 | cut -d= -f2)
TS="taskset -c ${CPUS:-0-47}"
module load cuda/12.9.1 gnu12/12.3.0 ucx/1.18.1-cuda hwloc/2.7.2 openmpi5/5.0.8-ucx-hwloc-cuda
export LD_LIBRARY_PATH=/home/gchilders/apps/lib:$LD_LIBRARY_PATH
export LIBRARY_PATH=/home/gchilders/apps/lib:$LIBRARY_PATH
export CPATH=/home/gchilders/apps/include:$CPATH
W=~/data/edsgpu; cd $W/${E6_SRC:-src3}
P=./e6prob_$SLURM_JOB_ID
$TS gcc -O2 -I. -c -o $P.o gpu_dev/e6prob.c && $TS ./libtool --mode=link gcc -fopenmp -o $P $P.o libecm.la -lgmp -lm > $W/e6_link_$SLURM_JOB_ID.log 2>&1 || { echo LINK FAILED; cat $W/e6_link_$SLURM_JOB_ID.log; exit 1; }
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
num () {
  case $1 in
    512) awk '$1=="c155" {print $2}' $W/cmp/nums_cmp.txt ;;
    661) sed -n 2p $W/nums.txt ;;
    8000) cat $W/n8000.txt ;;
    9000|10000|11000|12000) awk -v b=$1 '$1==b {print $2}' $W/e6big.txt ;;
    *) awk -v b=$1 '$1==b {print $2}' $W/e4_nums.txt ;;
  esac
}
for bits in "$@"; do
  N=$(num $bits)
  echo "## $bits bits: ${N:0:20}... ($(echo -n $N | wc -c) digits)"; date
  if [ $bits -le 2200 ]; then B1s=1e6; else B1s=1e5; fi
  out=$W/e6_s1_$bits.out
  echo "$N" | $TS ./ecm -gpu -sigma 3:1000 $B1s 1 > $out 2>&1
  awk -v b=$bits -v B1=$B1s '/Step 1 took/ {for (i=1;i<=NF;i++) if ($i=="Computing") c=$(i+1); g=$(NF-3); sub("ms","",g); printf "S1 %s %s %d %.4f\n", b, B1, c, g/c}' $out
  case $bits in
    512|661|1000) B1L="1e5 1e6 1e7 1e8" ;;
    2200|4096) B1L="1e5 1e6 1e7" ;;
    *) B1L="1e5 1e6" ;;
  esac
  B1L=${E6_B1L:-$B1L}
  B2S=""; CS=""
  for B1 in $B1L; do
    d=$($P $N $B1 -1 poly | awk 'NR==1 {print $8}')
    if [ $B1 = 1e8 ]; then ML="0.3 1 3"; else ML="0.3 1 3 10"; fi
    ML=${E6_ML:-$ML}
    for m in $ML; do
      B2=$(awk -v d=$d -v m=$m 'BEGIN {printf "%.0f", d*m}')
      B2S="$B2S $B2"
      for meth in poly eds; do
        $P $N $B1 $B2 $meth > $W/e6_p_$SLURM_JOB_ID.tmp
        echo "PROB $bits $B1 $m $B2 $meth $(sed -n 1p $W/e6_p_$SLURM_JOB_ID.tmp) | $(sed -n 4p $W/e6_p_$SLURM_JOB_ID.tmp | tr '\t' ' ')"
      done
    done
  done
  for B2 in $(echo $B2S | tr ' ' '\n' | sort -n | uniq); do
    # curves: about a minute of GPU work, from a rough cost model
    C=$(awk -v B2=$B2 -v b=$bits 'BEGIN {e=12*(B2/1e9)^0.6*(b/661)^1.7; c=int(60000/e/32)*32; if (c<32) c=32; if (c>2048) c=2048; print c}')
    case " $CS " in *" $C "*) ;; *)
      CS="$CS $C"; t0=$(date +%s%N)
      echo "$N" | $TS ./ecm -gpu -gpucurves $C -sigma 3:1000 1000 1000 > /dev/null 2>&1
      echo "BASE $bits $C $(( ($(date +%s%N) - t0) / 1000000 ))" ;;
    esac
    for meth in poly eds; do
      o=""; [ $meth = eds ] && o="-eds"
      if [ $meth = eds ]; then
        phi=$($P $N 1000 $B2 eds | awk 'NR==1 {for (i=1;i<=NF;i++) if ($i=="phi") print $(i+1)}')
        if [ -z "$phi" ] || [ $phi -gt 262142 ]; then echo "S2 $bits $meth $B2 $C - SKIP_phi_$phi"; continue; fi
      fi
      out=$W/e6_s2_${bits}_${meth}_$B2.out
      t0=$(date +%s%N)
      echo "$N" | timeout ${E6_TO:-1500} $TS ./ecm -gpu $o -gpucurves $C -sigma 3:1000 1000 $B2 > $out 2>&1
      rc=$?
      wall=$(( ($(date +%s%N) - t0) / 1000000 ))
      ms=$(grep -o "Step 2 took [0-9]*ms of CPU time / [0-9]*ms of GPU time\|Step 2 (EDS-BGS) on the GPU took [0-9]*ms" $out | grep -o "[0-9]*ms" | tail -1 | tr -d ms)
      st=ok; [ $rc = 124 ] && st=TIMEOUT; grep -q "cannot run" $out && st=CPU_FALLBACK
      echo "S2 $bits $meth $B2 $C ${ms:--} $wall $st"
    done
  done
done
rm -f $P $P.o $W/e6_p_$SLURM_JOB_ID.tmp
date
