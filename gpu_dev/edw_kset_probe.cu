/* edw_kset_probe.cu: one small kernel set (solo L_S, distributed L_D), to
   look at registers / spills / compile time of the kernels of one L
   without a full build:
     nvcc --compile -arch=sm_86 -O2 -I.. --ptxas-options=-v \
          -DL_S=21 -DL_D=4 edw_kset_probe.cu -o /tmp/probe.o */
#ifndef L_S
#define L_S 21
#endif
#ifndef L_D
#define L_D 4
#endif
#define GPU_KSET 99
#define GPU_KSET_SOLO_LO L_S
#define GPU_KSET_SOLO_HI L_S
#define GPU_KSET_DIST_LO (L_D ? L_D : 1)
#define GPU_KSET_DIST_HI L_D
#include "gpu_kset.cuh"
