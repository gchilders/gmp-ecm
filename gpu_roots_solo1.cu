/* gpu_roots_solo1.cu: solo roots kernels for L = 4, 6, 8, 10, 12, 14, 16, 18 (gpu_roots_solo.cuh).
   Copyright 2026 Greg Childers; GPL version 3 or later (see
   gpu_roots_solo.cuh). */

#include "gpu_roots_solo.cuh"

RT_SOLO_PART (1, rt_solo_put<4> (t); rt_solo_put<6> (t); rt_solo_put<8> (t); rt_solo_put<10> (t); rt_solo_put<12> (t); rt_solo_put<14> (t); rt_solo_put<16> (t); rt_solo_put<18> (t);)
