/* roots_solo_bench.cu: where the time of the solo roots step goes
   (gpu_roots_sb.cuh): the step kernel itself, against the same Edwards
   additions with the second point in registers (no memory traffic) and
   with it in memory at a fixed place (cache hits).

   nvcc -O2 -arch=sm_86 -I.. -DBL=22 -o roots_solo_bench roots_solo_bench.cu
   ./roots_solo_bench [INSTANCES [S]] */

#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <cuda.h>
#include "../cudacommon.h"
#include "../gpu_roots_sb.cuh"

#ifndef KMINB
#define KMINB 1
#endif
#ifndef BL
#define BL 22
#endif

template<int L>
__global__ void __launch_bounds__ (GPU_TPB, KMINB)
k_step (uint32_t ninst, uint32_t S, uint32_t *state, const uint32_t *cst,
        uint32_t steps, uint32_t *num, uint32_t *den, const uint32_t *Ng)
{
  rt_sgroup g;
  g.init (1);
  rt_step_body<L> (g, 1, ninst, ninst, S, state, cst, NULL, 0, ninst * steps,
                   0, steps, num, den, Ng, 1u);
}

/* ITERS lean additions, q in registers (a struct whose load copies) */
template<int L>
struct rt_qr {
  const rt_pt<L> *q;
  GM_DEV void load (uint32_t (&x)[L], int k) const
  {
    const uint32_t *s = k == 0 ? q->X : k == 1 ? q->Y : k == 2 ? q->Z : q->T;
#pragma unroll
    for (int j = 0; j < L; j++)
      x[j] = s[j];
  }
};

/* ITERS lean additions p += q: MODE 0: q at one place; 1: at one of 1024
   places (L1/L2); 2: q the progression point i % 13 of this thread in
   STATE (blocked layout, DRAM), 3: as 2 and p stored there too */
template<int L, int MODE>
__global__ void __launch_bounds__ (GPU_TPB)
k_reg (uint32_t iters, uint32_t *out, const uint32_t *cst,
       const uint32_t *qmem, uint32_t *state)
{
  rt_sgroup g;
  g.init (1);
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const rt_mod<L, true> M (g, NULL, 0);
  rt_pt<L> p;
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      p.X[k] = t ^ k;
      p.Y[k] = t + k;
      p.Z[k] = 1;
      p.T[k] = k;
    }
  p.X[L - 1] = p.Y[L - 1] = p.T[L - 1] = 0;
  for (uint32_t i = 0; i < iters; i++)
    {
      if (MODE == 0)
        rt_add_lean<L> (g, p, rt_qc<L> { qmem, 0, L, 0 }, cst, L, 0, M.n (),
                        M.n2 (), 1u);
      else if (MODE == 1)
        rt_add_lean<L> (g, p, rt_qc<L> { qmem, (size_t) (t & 1023) * 4, L,
                                          0 }, cst, L, 0, M.n (), M.n2 (),
                        1u);
      else
        {
          rt_add_lean<L> (g, p, rt_qi<L, true> { state, (size_t) (i % 13) * 4,
                                                 52, t }, cst, L, 0, M.n (),
                          M.n2 (), 1u);
          if (MODE == 3)
            rt_istore_pt<L, true> (state, p, (size_t) ((i + 5) % 13) * 4, 52,
                                   t);
        }
    }
#pragma unroll
  for (int k = 0; k < L; k++)
    out[(size_t) t * L + k] = p.X[k] ^ p.Y[k] ^ p.Z[k] ^ p.T[k];
}

template<int MODE>
static void
run_reg (uint32_t ninst, uint32_t *num, uint32_t *cst, uint32_t *qmem,
         uint32_t *state, const char *what)
{
  cudaEvent_t a, b;
  cudaEventCreate (&a);
  cudaEventCreate (&b);
  const uint32_t blocks = (ninst + GPU_TPB - 1) / GPU_TPB;
  const uint32_t iters = 52;
  float ms;
  for (int r = 0; r < 3; r++)
    {
      cudaEventRecord (a);
      k_reg<BL, MODE><<<blocks, GPU_TPB>>> (iters, num, cst, qmem, state);
      cudaEventRecord (b);
      CUDA_CHECK (cudaEventSynchronize (b));
      cudaEventElapsedTime (&ms, a, b);
    }
  printf ("  lean additions, q %s: %.3f ns per addition\n", what,
          ms * 1e6 / ((double) ninst * iters));
}

int
main (int argc, char **argv)
{
  const uint32_t ninst = argc > 1 ? atoi (argv[1]) : 11776;
  const uint32_t S = argc > 2 ? atoi (argv[2]) : 12;
  const int L = BL;
  std::vector<uint32_t> h (2 * RT_SOLO_MAX_L, 0);
  for (int k = 0; k < L; k++)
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
  uint32_t *state, *cst, *num, *qmem;
  const uint32_t steps = 4;
  CUDA_CHECK (cudaMalloc (&state, (size_t) (S + 1) * 4 * L * ninst * 4));
  CUDA_CHECK (cudaMemset (state, 0, (size_t) (S + 1) * 4 * L * ninst * 4));
  CUDA_CHECK (cudaMalloc (&cst, RC_COUNT * L * 4));
  CUDA_CHECK (cudaMemset (cst, 0, RC_COUNT * L * 4));
  CUDA_CHECK (cudaMalloc (&num, (size_t) 2 * ninst * steps * L * 4));
  CUDA_CHECK (cudaMalloc (&qmem, (size_t) 4096 * L * 4));
  CUDA_CHECK (cudaMemset (qmem, 0, (size_t) 4096 * L * 4));
  cudaEvent_t a, b;
  cudaEventCreate (&a);
  cudaEventCreate (&b);
  CUDA_CHECK (cudaFuncSetAttribute (k_step<BL>, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared));
  const uint32_t blocks = (ninst + GPU_TPB - 1) / GPU_TPB;
  float ms;
  for (int r = 0; r < 3; r++)
    {
      cudaEventRecord (a);
      k_step<BL><<<blocks, GPU_TPB, RT_STAGE_BYTES (BL)>>> (ninst, S, state, cst, steps, num,
                                       num + (size_t) ninst * steps * L, NULL);
      cudaEventRecord (b);
      CUDA_CHECK (cudaEventSynchronize (b));
      cudaEventElapsedTime (&ms, a, b);
    }
  printf ("L=%d inst=%u S=%u: step kernel %.3f ns per addition\n", L, ninst,
          S, ms * 1e6 / ((double) ninst * steps * S));
  uint32_t *st2;
  CUDA_CHECK (cudaMalloc (&st2, (size_t) 13 * 4 * L * ninst * 4 + 4096));
  CUDA_CHECK (cudaMemset (st2, 0, (size_t) 13 * 4 * L * ninst * 4));
  run_reg<0> (ninst, num, cst, qmem, st2, "at one place");
  run_reg<1> (ninst, num, cst, qmem, st2, "at 1024 places (L1/L2)");
  run_reg<2> (ninst, num, cst, qmem, st2, "from DRAM, blocked");
  run_reg<3> (ninst, num, cst, qmem, st2, "from DRAM, blocked, + stores");
  return 0;
}
