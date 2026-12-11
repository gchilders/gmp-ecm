#!/bin/bash
#SBATCH -J ecmP4b
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 05:00:00
#SBATCH -o /home/gchilders/data/edsgpu/p4_ph2_%j.out
# phase 2: incremental make, tests, stage-2 check, param 4 vs 3 benchmark
CPUS=$(scontrol show job -d $SLURM_JOB_ID | grep -o "CPU_IDs=[0-9,-]*" | head -1 | cut -d= -f2)
module load cuda/12.9.1 gnu12/12.3.0 ucx/1.18.1-cuda hwloc/2.7.2 openmpi5/5.0.8-ucx-hwloc-cuda
export LD_LIBRARY_PATH=/home/gchilders/apps/lib:$LD_LIBRARY_PATH
export LIBRARY_PATH=/home/gchilders/apps/lib:$LIBRARY_PATH CPATH=/home/gchilders/apps/include:$CPATH
D=~/data/edsgpu; cd $D/p4 || exit 1
G=${CUDA_VISIBLE_DEVICES:-0}; G=${G%%,*}
GPU=$(nvidia-smi -i $G --query-gpu=name --format=csv,noheader | tr -d ' ')
echo "GPU $GPU"; date
T="taskset -c ${CPUS:-0-7}"
if ! $T make -j8 ecm > $D/p4_ph2_make.log 2>&1; then echo MAKE FAILED; tail -30 $D/p4_ph2_make.log; exit 1; fi
echo "make ok, warnings: $(grep -c 'warning:' $D/p4_ph2_make.log)"
$T ./test.gpuecm ./ecm > $D/p4_ph2_test_$GPU.log 2>&1; echo "test.gpuecm rc=$?"; tail -2 $D/p4_ph2_test_$GPU.log
$T ./test.eds ./ecm > $D/p4_ph2_eds_$GPU.log 2>&1; echo "test.eds rc=$?"; tail -1 $D/p4_ph2_eds_$GPU.log
$T python3 $D/p4_s2.py 640 | tail -1
date
mkdir -p $D/bench4
for B1 in 3e6 11e6; do
  while read bits b n; do
    for P in 4 3; do
      o=$D/bench4/p${P}_${bits}_${B1}.out
      echo $n | $T timeout 2400 ./ecm -gpu -v -param $P -eds $B1 > $o 2>&1
      echo "bench P=$P bits=$bits B1=$B1 rc=$? $(grep -h 'Step 1 took\|Step 2 took' $o | tr '\n' ' ')"
    done
  done < $D/p4_bench_nums.txt
  date
done
