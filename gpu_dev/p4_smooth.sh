#!/bin/bash
#SBATCH -J ecmP4sm
#SBATCH -p p_nsm_compute
#SBATCH -q q_nsm_faculty_w
#SBATCH -c 46
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /home/gchilders/data/edsgpu/p4_smooth_%j.out
module load cuda/12.9.1 gnu12/12.3.0 ucx/1.18.1-cuda hwloc/2.7.2 openmpi5/5.0.8-ucx-hwloc-cuda
export LD_LIBRARY_PATH=/home/gchilders/data/edsgpu/p4/cudastub:/home/gchilders/apps/lib:$LD_LIBRARY_PATH
cd ~/data/edsgpu/p4 || exit 1
gcc -O2 -I. -I/home/gchilders/apps/include -o p4_prob ../p4_prob.c .libs/libecm.a \
    -L/home/gchilders/apps/lib -lgmp -lm || exit 1
echo "2000 1e12" | ./p4_prob
date; python3 ../p4_smooth.py 46; date
