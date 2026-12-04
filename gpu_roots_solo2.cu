/* gpu_roots_solo2.cu: solo roots kernels for L = 20, 22, 24 (gpu_roots_solo.cuh).
   Copyright 2026 Greg Childers; GPL version 3 or later (see
   gpu_roots_solo.cuh). */

#include "gpu_roots_solo.cuh"

RT_SOLO_PART (2, rt_solo_put<20> (t); rt_solo_put<22> (t); rt_solo_put<24> (t);)
