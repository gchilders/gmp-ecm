/* gpu_roots_solo3.cu: solo roots kernels for L = 26, 28 (gpu_roots_solo.cuh).
   Copyright 2026 Greg Childers; GPL version 3 or later (see
   gpu_roots_solo.cuh). */

#include "gpu_roots_solo.cuh"

RT_SOLO_PART (3, rt_solo_put<26> (t); rt_solo_put<28> (t);)
