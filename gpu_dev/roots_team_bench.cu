/* roots_team_bench.cu: ns per Edwards addition of the roots' team step
   kernel (gpu_roots_team.cuh, the table in registers) against the step
   kernel of gpu_roots_sb.cuh, solo (BL limbs) or TPI x BL, on zeros (the
   products do not depend on the data), at the fill of gpu_roots.cu (256
   threads per SM) or THREADS.

   nvcc -O2 -arch=sm_86 -I.. -DBL=22 -DTPI=1 -o roots_team_bench roots_team_bench.cu
   ./roots_team_bench [S [THREADS [STEPS]]] */

#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <cuda.h>
#include "../cudacommon.h"
#include "../gpu_roots_team.cuh"

#ifndef BL
#define BL 22
#endif
#ifndef TPI
#define TPI 1
#endif

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
k_old (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S, uint32_t *state,
       const uint32_t *cst, uint32_t steps, uint32_t *num, uint32_t *den,
       const uint32_t *Ng)
{
#if TPI == 1
  rt_sgroup g;
  g.init (1);
#else
  gm_group g;
  g.init (tpi);
#endif
  rt_step_body<L> (g, tpi, ninst, nr, S, state, cst, NULL, 0, nr * steps,
                   0, steps, num, den, Ng, 1u);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
k_team (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
        uint32_t *state, const uint32_t *cst, uint32_t steps, uint32_t *num,
        uint32_t *den, const uint32_t *Ng)
{
#if TPI == 1
  rt_sgroup g;
  g.init (1);
#else
  gm_group g;
  g.init (tpi);
#endif
  rt_tstep_body<L> (g, tpi, ninst, nr, S, state, cst, NULL, 0,
                    nr * steps, 0, steps, num, den, Ng, 1u);
}

int
main (int argc, char **argv)
{
  const uint32_t S = argc > 1 ? atoi (argv[1]) : 3;
  const uint32_t threads = argc > 2 ? atoi (argv[2]) : 256 * 46;
  const uint32_t steps = argc > 3 ? atoi (argv[3]) : 32;
  const int L = BL, tpi = TPI, n = L * TPI;
  std::vector<uint32_t> h (2 * RT_SOLO_MAX_L, 0);
  for (int k = 0; k < L && k < RT_SOLO_MAX_L; k++)
    h[k] = 0x9e3779b9u * (k + 1);
  h[L - 1] = 0x0fffffff;
  h[0] |= 1;
  uint32_t c = 0;
  for (int k = 0; k < L; k++)
    {
      h[RT_SOLO_MAX_L + k] = (h[k] << 1) | c;
      c = h[k] >> 31;
    }
  CUDA_CHECK (cudaMemcpyToSymbol (rt_cN, h.data (), h.size () * 4));
  uint32_t *Ng;
  CUDA_CHECK (cudaMalloc (&Ng, n * 4));
  CUDA_CHECK (cudaMemset (Ng, 0, n * 4));
  /* old: one instance per TPI threads; team: per S TPI lanes */
  const uint32_t ninst_old = (threads / tpi + 127) / 128 * 128;
  const uint32_t tpw = rt_team_tpw (S, tpi);
  const uint32_t ninst_team = threads / 32 * tpw;
  const uint32_t ninst = std::max (ninst_old, ninst_team);
  const uint32_t nr = 64;
  uint32_t *state, *cst, *num;
  size_t sw = (size_t) (S + 1) * 4 * n * (ninst + nr) * 4;
  CUDA_CHECK (cudaMalloc (&state, sw));
  CUDA_CHECK (cudaMemset (state, 0, sw));
  CUDA_CHECK (cudaMalloc (&cst, (size_t) RC_COUNT * n * 4 * (ninst / nr + 1)));
  CUDA_CHECK (cudaMemset (cst, 0, (size_t) RC_COUNT * n * 4 * (ninst / nr + 1)));
  const size_t nw = (size_t) ninst * steps * n;
  CUDA_CHECK (cudaMalloc (&num, 2 * nw * 4));
  CUDA_CHECK (cudaFuncSetAttribute (k_old<BL>, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared));
  cudaEvent_t a, b;
  cudaEventCreate (&a);
  cudaEventCreate (&b);
  float ms;
  for (int r = 0; r < 3; r++)
    {
      cudaEventRecord (a);
      k_old<BL><<<ninst_old * tpi / GPU_TPB, GPU_TPB, TPI == 1 ? RT_STAGE_BYTES (BL) : 0>>> (
          tpi, ninst_old, nr, S, state, cst, steps, num, num + nw, Ng);
      cudaEventRecord (b);
      CUDA_CHECK (cudaEventSynchronize (b));
      CUDA_CHECK (cudaGetLastError ());
      cudaEventElapsedTime (&ms, a, b);
    }
  printf ("%d x %d S=%u: old step %u inst: %.3f ns per addition\n", tpi, L,
          S, ninst_old, ms * 1e6 / ((double) ninst_old * steps * S));
  if (tpw == 0)
    return 0;
  for (int r = 0; r < 3; r++)
    {
      cudaEventRecord (a);
      k_team<BL><<<(ninst_team / tpw * 32 + GPU_TPB - 1) / GPU_TPB, GPU_TPB>>> (
          tpi, ninst_team, nr, S, state, cst, steps, num, num + nw, Ng);
      cudaEventRecord (b);
      CUDA_CHECK (cudaEventSynchronize (b));
      CUDA_CHECK (cudaGetLastError ());
      cudaEventElapsedTime (&ms, a, b);
    }
  printf ("%d x %d S=%u: team step %u inst (%u per warp): %.3f ns per addition\n",
          tpi, L, S, ninst_team, tpw,
          ms * 1e6 / ((double) ninst_team * steps * S));
  return 0;
}
