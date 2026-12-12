/* gpu_roots_solo4.cu: solo roots kernels for L = 30, 32 (gpu_roots_solo.cuh).
   Copyright 2026 Greg Childers; GPL version 3 or later (see
   gpu_roots_solo.cuh). */

#include "gpu_roots_solo.cuh"

RT_SOLO_PART (4, rt_solo_put<30> (t); rt_solo_put<32> (t);)
