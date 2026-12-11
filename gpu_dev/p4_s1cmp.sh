#!/bin/bash
#SBATCH -J ecmS1cmp
#SBATCH -p p_gpu_h200
#SBATCH -q q_gpu_h200
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o /home/gchilders/data/edsgpu/s1cmp_%j.out
# -param 4 stage 1: his eds-stage2 build (mod90, sm90 only) vs our
# integrated gpu-param4 build (p4, sm75/80/90), same GPU, inputs, sigmas
CPUS=$(scontrol show job -d $SLURM_JOB_ID | grep -o "CPU_IDs=[0-9,-]*" | head -1 | cut -d= -f2)
module load cuda/12.9.1 gnu12/12.3.0 ucx/1.18.1-cuda hwloc/2.7.2 openmpi5/5.0.8-ucx-hwloc-cuda
export LD_LIBRARY_PATH=/home/gchilders/apps/lib:$LD_LIBRARY_PATH
D=~/data/edsgpu; W=$D/s1cmp; mkdir -p $W; cd $W || exit 1
G=${CUDA_VISIBLE_DEVICES:-0}; G=${G%%,*}
echo "GPU $(nvidia-smi -i $G --query-gpu=name --format=csv,noheader)"; date
T="taskset -c ${CPUS:-0-7}"
B1=1000000
{ while read bits b n; do echo "$bits $n"; done < $D/p4_bench_nums.txt; echo "sp1019 (2^1019+1)/3"; } > nums.txt
for rep in 1 2; do
  while read tag n; do
    for who in mod90 p4; do
      o=${who}_${tag}_r$rep
      echo "$n" | $T $D/$who/ecm -gpu -v -param 4 -sigma 4:1000 -save $o.save $B1 0 > $o.out 2>&1
      rc=$?
      s1=$(grep -o "Computing [0-9]* Step 1 took [0-9]*ms of CPU time / [0-9]*ms of GPU" $o.out)
      ar=$(grep -o "[0-9]*-bit arithmetic (TPI=[0-9]*, L=[0-9]*), [0-9]* curves in [0-9]* sub-batch" $o.out | head -1)
      echo "rep $rep $tag $who rc=$rc | $s1 | $ar"
    done
    if cmp -s <(grep -o "X=0x[0-9a-f]*" mod90_${tag}_r$rep.save) <(grep -o "X=0x[0-9a-f]*" p4_${tag}_r$rep.save); then
      echo "rep $rep $tag residues identical ($(grep -c X= p4_${tag}_r$rep.save) curves)"
    else echo "rep $rep $tag RESIDUES DIFFER"; fi
  done < nums.txt
done
date
