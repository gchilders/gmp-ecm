/* gpu_roots_solo.cuh: the roots' schoolbook kernels with one thread per
   instance (solo, see gpu_roots_sb.cuh), instantiated for a few L in each
   of gpu_roots_solo1.cu .. gpu_roots_solo4.cu (compiled in parallel with
   gpu_roots.cu; registered by gpu_roots_solo.cu).

  Copyright 2026 Greg Childers

  This program is free software; you can redistribute it and/or modify it
  under the terms of the GNU General Public License as published by the
  Free Software Foundation; either version 3 of the License, or (at your
  option) any later version.

  This program is distributed in the hope that it will be useful, but WITHOUT
  ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
  FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
  more details.

  You should have received a copy of the GNU General Public License along
  with this program; see the file COPYING.  If not, write to the Free
  Software Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA
  02111-1307, USA.
*/

#ifndef _GPU_ROOTS_SOLO_CUH
#define _GPU_ROOTS_SOLO_CUH

#include <string.h>
#include <cuda.h>
#include "cudacommon.h"
#include "gpu_roots_sb.cuh"

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_setup_skernel (uint32_t tpi, int mode, uint32_t count,
                  const uint32_t * __restrict__ cst, uint32_t * __restrict__ W,
                  uint32_t K, uint32_t w, uint32_t nw, uint32_t k0,
                  uint32_t k1, uint32_t E, uint32_t nr, uint32_t S,
                  const uint8_t * __restrict__ dig,
                  const uint8_t * __restrict__ sgn,
                  uint32_t * __restrict__ state, uint32_t Ts,
                  const uint32_t * __restrict__ Ng,
                  const uint32_t * __restrict__ oneg, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_setup_body<L> (g, 1, mode, count, cst, W, K, w, nw, k0, k1, E, nr, S,
                    dig, sgn, state, Ts, Ng, oneg, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_step_skernel (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
                 uint32_t * __restrict__ state,
                 const uint32_t * __restrict__ cst,
                 const int32_t * __restrict__ slots, uint64_t base,
                 uint32_t dF, uint32_t it0, uint32_t it1,
                 uint32_t * __restrict__ num, uint32_t * __restrict__ den,
                 const uint32_t * __restrict__ Ng, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_step_body<L> (g, 1, ninst, nr, S, state, cst, slots, base, dF, it0, it1,
                   num, den, Ng, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_vec_skernel (uint32_t tpi, int mode, uint64_t count,
                const uint32_t * __restrict__ a, uint64_t na,
                uint32_t * __restrict__ b, uint32_t * __restrict__ out,
                uint32_t nl, const uint32_t * __restrict__ Ng,
                const uint32_t * __restrict__ oneg, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_vec_body<L> (g, 1, mode, count, a, na, b, out, nl, Ng, oneg, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_tree_skernel (uint32_t tpi, uint64_t count, uint32_t d,
                 const uint32_t * __restrict__ in, uint32_t * __restrict__ out,
                 uint32_t nl, const uint32_t * __restrict__ Ng,
                 const uint32_t * __restrict__ R2g, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_tree_body<L> (g, 1, count, d, in, out, nl, Ng, R2g, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_mp_skernel (uint32_t tpi, uint64_t count, uint32_t half,
               const uint32_t * __restrict__ tv,
               const uint32_t * __restrict__ tree, uint32_t * __restrict__ out,
               uint32_t nl, const uint32_t * __restrict__ Ng,
               const uint32_t * __restrict__ R2g, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_mp_body<L> (g, 1, count, half, tv, tree, out, nl, Ng, R2g, np0);
}

template<int L>
static void
rt_solo_put (rt_kset *t)
{
  t[L].setup = rt_setup_skernel<L>;
  t[L].step = rt_step_skernel<L>;
  t[L].vec = rt_vec_skernel<L>;
  t[L].tree = rt_tree_skernel<L>;
  t[L].mp = rt_mp_skernel<L>;
  t[L].step_smem = RT_STAGE_BYTES (L);
  /* two blocks per SM (the registers allow two) need their buffers */
  CUDA_CHECK (cudaFuncSetAttribute (rt_step_skernel<L>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    (int) cudaSharedmemCarveoutMaxShared));
}

/* part P of the solo kernels: their entries into T (RT_SOLO_MAX_L + 1 of
   them) if T, the modulus H (N at 0, 2N at RT_SOLO_MAX_L) into this
   unit's constant memory if H */
#define RT_SOLO_PART(P, ...)                                                 \
  void rt_solo_part##P (rt_kset *t, const uint32_t *h)                      \
  {                                                                         \
    if (t != NULL)                                                          \
      {                                                                     \
        __VA_ARGS__                                                         \
      }                                                                     \
    if (h != NULL)                                                          \
      CUDA_CHECK (cudaMemcpyToSymbol (rt_cN, h,                             \
                                      2 * RT_SOLO_MAX_L * sizeof (uint32_t))); \
  }

#endif /* _GPU_ROOTS_SOLO_CUH */
