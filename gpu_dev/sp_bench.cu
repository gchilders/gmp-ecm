/* sp_bench.cu: the special-form Edwards stage-1 kernels (gpu_sp.cuh, F =
   2^nb -/+ 1) against the generic production kernel (gpu_edw_kernel.cuh,
   modulus N) at one solo L, each at its own full-GPU curve count, on the
   planner's synthetic stream (12 doublings + 1 addition per op, random
   16-entry table index and sign) with random data.  Standalone (does not
   link libecm, so the kernels here are the only copies).

   nvcc -O3 -arch=sm_86 -std=c++17 -I.. -DL_=16 -o sp_bench_16 sp_bench.cu
   flock bench/.gpu.lock ./sp_bench_16 [reps]
   -DGPU_EDW_SP_SPLIT=0|2 forces the special kernels' layout. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include "gpu_edw_kernel.cuh"

#ifndef L_
#define L_ 16
#endif
constexpr int L = L_;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf (stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString (e_)); exit (1); } } while (0)

typedef void (*kfn) (const uint32_t *, uint32_t, uint32_t *, const uint32_t *,
                     uint32_t, const uint32_t *, uint32_t, uint32_t,
                     gpu_edw_const);

static uint32_t rnd_state = 1;
static uint32_t rnd () { rnd_state = rnd_state * 1103515245u + 12345u; return rnd_state ^ (rnd_state >> 15); }

/* ns per curve-bit (13 bits per op) and curves */
static double
time_kernel (kfn k, uint32_t sw, int reps, uint32_t *curves_out, int *regs)
{
  int dev = 0, sms = 0, blocks = 0;
  CK (cudaDeviceGetAttribute (&sms, cudaDevAttrMultiProcessorCount, dev));
  CK (cudaOccupancyMaxActiveBlocksPerMultiprocessor (&blocks, (const void *) k, GPU_TPB, 0));
  cudaFuncAttributes fa;
  CK (cudaFuncGetAttributes (&fa, (const void *) k));
  *regs = fa.numRegs * 1000 + (int) fa.localSizeBytes;
  const uint32_t curves = blocks * sms * GPU_TPB, nthr = curves;
  *curves_out = curves;
  const uint32_t nent = 16;
  const size_t cs = (size_t) L * nthr;
  std::vector<uint32_t> ops (8192);
  for (auto &o : ops)
    {
      uint32_t r = rnd ();
      o = (12u << GPU_EDW_OP_SHIFT) | (r % nent) | ((r >> 8) & 1 ? GPU_EDW_OP_NEG : 0);
    }
  /* data below 2^(32 L - 6) (below F and N here) */
  std::vector<uint32_t> st (3 * cs), tb ((size_t) nent * 3 * cs);
  for (size_t i = 0; i < st.size (); i++)
    st[i] = (i / nthr) % L == L - 1 ? rnd () >> 6 : rnd ();
  for (size_t i = 0; i < tb.size (); i++)
    tb[i] = (i / nthr) % L == L - 1 ? rnd () >> 6 : rnd ();
  uint32_t *gops, *gst, *gtb, *gst0;
  CK (cudaMalloc (&gops, ops.size () * 4));
  CK (cudaMemcpy (gops, ops.data (), ops.size () * 4, cudaMemcpyHostToDevice));
  CK (cudaMalloc (&gst, st.size () * 4));
  CK (cudaMalloc (&gst0, st.size () * 4));
  CK (cudaMemcpy (gst0, st.data (), st.size () * 4, cudaMemcpyHostToDevice));
  CK (cudaMalloc (&gtb, tb.size () * 4));
  CK (cudaMemcpy (gtb, tb.data (), tb.size () * 4, cudaMemcpyHostToDevice));
  gpu_edw_const kc;
  memset (&kc, 0, sizeof kc);
  /* a modulus of 32 L - 6 bits, odd: 2^(32L-6) - 1 for both kinds */
  for (int j = 0; j < L; j++)
    kc.N[j] = 0xffffffffu;
  kc.N[L - 1] = 0xffffffffu >> 6;
  for (int j = 0; j < L; j++)
    {
      kc.N2[j] = (kc.N[j] << 1) | (j ? kc.N[j - 1] >> 31 : 0);
      kc.N4[j] = (kc.N[j] << 2) | (j ? kc.N[j - 1] >> 30 : 0);
    }
  const uint32_t mp0 = 1;   /* -(2^k - 1)^-1 mod 2^32 = 1 */
  const uint32_t np = sw ? sw : mp0;
  cudaEvent_t e0, e1;
  CK (cudaEventCreate (&e0));
  CK (cudaEventCreate (&e1));
  const uint32_t blocksn = nthr / GPU_TPB;
  CK (cudaMemcpy (gst, gst0, st.size () * 4, cudaMemcpyDeviceToDevice));
  k<<<blocksn, GPU_TPB>>> (gops, 4, gst, gtb, nthr, NULL, np, 1, kc);
  CK (cudaGetLastError ());
  CK (cudaDeviceSynchronize ());
  uint32_t n = 4;
  float ms = 0;
  for (;;)
    {
      CK (cudaEventRecord (e0));
      k<<<blocksn, GPU_TPB>>> (gops, n, gst, gtb, nthr, NULL, np, 1, kc);
      CK (cudaEventRecord (e1));
      CK (cudaEventSynchronize (e1));
      CK (cudaEventElapsedTime (&ms, e0, e1));
      if (ms >= 60 || n >= ops.size ())
        break;
      n = std::min<uint32_t> (ops.size (), n * 2);
    }
  std::vector<double> v;
  for (int r = 0; r < reps; r++)
    {
      CK (cudaEventRecord (e0));
      k<<<blocksn, GPU_TPB>>> (gops, n, gst, gtb, nthr, NULL, np, 1, kc);
      CK (cudaEventRecord (e1));
      CK (cudaEventSynchronize (e1));
      CK (cudaEventElapsedTime (&ms, e0, e1));
      v.push_back (ms);
    }
  std::sort (v.begin (), v.end ());
  CK (cudaFree (gops)); CK (cudaFree (gst)); CK (cudaFree (gst0)); CK (cudaFree (gtb));
  CK (cudaEventDestroy (e0)); CK (cudaEventDestroy (e1));
  return v[v.size () / 2] * 1e6 / ((double) n * 13 * curves);
}

int
main (int argc, char **argv)
{
  int reps = argc > 1 ? atoi (argv[1]) : 5;
  struct V { const char *name; kfn k; uint32_t sw; };
  /* s for ws = 0 and ws = 1 */
  const uint32_t s0 = 12, s1 = 33;
  std::vector<V> vs = {
#ifndef SP_NO_GENERIC
    { "generic", edw_stage1_kernel<L, true, -1, true>, 0 },
#endif
    { "sp-1 ws0", edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<-1, 0> >, s0 },
    { "sp+1 ws0", edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<1, 0> >, s0 },
#ifdef SP_BENCH_FULL
    { "sp-1 ws1", edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<-1, 1> >, s1 },
    { "sp+1 ws1", edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<1, 1> >, s1 },
#endif
  };

  printf ("L=%d layout sp %d generic %d\n", L, gpu_edw_sp_layout<L>::value,
          gpu_edw_layout<L>::value);
  printf ("%-12s %6s %6s %7s %10s %7s\n", "kernel", "regs", "local", "curves", "ns/bit", "ratio");
  double g = argc > 2 ? atof (argv[2]) : 0;
  for (auto &x : vs)
    {
      uint32_t c;
      int rg;
      double t = time_kernel (x.k, x.sw, reps, &c, &rg);
      if (g == 0)
        g = t;
      printf ("%-12s %6d %6d %7u %10.4f %7.3f\n", x.name, rg / 1000, rg % 1000, c, t, g / t);
      fflush (stdout);
    }
  return 0;
}
