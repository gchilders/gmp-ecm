/* s1_bench.cu: stage-1 ladder kernel throughput and correctness at one
   solo shape (TPI = 1, L limbs), checked against a GMP ladder.

   nvcc -O3 -arch=sm_86 -std=c++17 -I.. -DL_=28 -o s1_bench s1_bench.cu -lgmp
   flock bench/.gpu.lock ./s1_bench [bits [curves]]

   Prints registers / spills of the kernel, us per curve-bit over a full
   GPU, and modmul/s (8 per bit).  Define TPI_=2.. for a distributed shape. */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <vector>
#include <gmp.h>
#include "gpu_stage1_kernel.cuh"

#ifndef L_
#define L_ 28
#endif
#ifndef TPI_
#define TPI_ 1
#endif
#define SOLO_ (TPI_ == 1)

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf (stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString (e_)); exit (1); } } while (0)

static void
host_ladder (mpz_t aX, mpz_t aZ, mpz_t bX, mpz_t bZ, const mpz_t N,
             const mpz_t Rinv, const mpz_t inv32, uint32_t d,
             const uint32_t *s, uint64_t nbits, uint64_t start, uint64_t cnt)
{
  mpz_t t1, t2, u, v, w, CB, DA, AA, BB, K;
  mpz_inits (t1, t2, u, v, w, CB, DA, AA, BB, K, NULL);
#define MM(r, a, b) do { mpz_mul (r, a, b); mpz_mul (r, r, Rinv); mpz_mod (r, r, N); } while (0)
  int swapped = 0;
  for (uint64_t b = start; b < start + cnt; b++)
    {
      uint64_t nth = nbits - 1 - b;
      int bit = (s[nth >> 5] >> (nth & 31)) & 1;
      if (bit != swapped)
        {
          swapped = bit;
          mpz_swap (aX, bX);
          mpz_swap (aZ, bZ);
        }
      mpz_add (t1, bZ, bX);
      mpz_sub (v, bZ, bX);
      mpz_add (w, aZ, aX);
      mpz_sub (u, aZ, aX);
      MM (CB, t1, u);
      MM (DA, v, w);
      MM (AA, w, w);
      MM (BB, u, u);
      mpz_sub (K, AA, BB);
      MM (aX, AA, BB);
      mpz_mul_ui (t2, K, d);
      mpz_mul (t2, t2, inv32);
      mpz_add (t2, t2, BB);
      MM (aZ, K, t2);
      mpz_add (t1, DA, CB);
      MM (bX, t1, t1);
      mpz_sub (t1, DA, CB);
      MM (bZ, t1, t1);
      mpz_mul_2exp (bZ, bZ, 1);
      mpz_mod (bZ, bZ, N);
    }
  if (swapped)
    {
      mpz_swap (aX, bX);
      mpz_swap (aZ, bZ);
    }
  mpz_clears (t1, t2, u, v, w, CB, DA, AA, BB, K, NULL);
}

int
main (int argc, char **argv)
{
  const int n = TPI_ * L_;
  uint64_t tbits = argc > 1 ? atoll (argv[1]) : 2000;
  auto fn = gpu_stage1_kernel<L_, SOLO_>;
  cudaFuncAttributes fa;
  CK (cudaFuncGetAttributes (&fa, (const void *) fn));
  int blocks = 0, sms = 0;
  CK (cudaOccupancyMaxActiveBlocksPerMultiprocessor (&blocks, (const void *) fn,
                                                     GPU_TPB, 0));
  CK (cudaDeviceGetAttribute (&sms, cudaDevAttrMultiProcessorCount, 0));
  uint32_t curves = argc > 2 ? atoi (argv[2]) : blocks * sms * (GPU_TPB / TPI_);
  printf ("TPI=%d L=%d: %d regs, %zu B local, %d blocks/SM, %u curves\n",
          TPI_, L_, fa.numRegs, fa.localSizeBytes, blocks, curves);

  gmp_randstate_t rs;
  gmp_randinit_default (rs);
  gmp_randseed_ui (rs, 12345);
  mpz_t N, R, Rinv, inv32, x;
  mpz_inits (N, R, Rinv, inv32, x, NULL);
  mpz_urandomb (N, rs, 32 * n - GPU_SPARE_BITS);
  mpz_setbit (N, 32 * n - GPU_SPARE_BITS - 1);
  mpz_setbit (N, 0);
  mpz_setbit (R, 32 * n);
  mpz_invert (Rinv, R, N);
  mpz_ui_pow_ui (inv32, 2, 32);
  mpz_invert (inv32, inv32, N);

  const uint64_t s_nbits = 1 << 16;
  std::vector<uint32_t> s (s_nbits / 32);
  for (auto &w : s)
    w = (uint32_t) gmp_urandomb_ui (rs, 32);
  s.back () |= 0x80000000u;

  std::vector<uint32_t> data ((size_t) curves * 4 * n), Nl (n);
  gpu_to_limbs (Nl.data (), n, N);
  for (uint32_t i = 0; i < curves; i++)
    for (int k = 0; k < 4; k++)
      {
        mpz_urandomm (x, rs, N);
        gpu_to_limbs (&data[(size_t) i * 4 * n + k * n], n, x);
      }
  uint32_t np0 = gpu_find_np0 (N), sigma0 = 0x9e3779b9u;
  gpu_s1_const kc = {};
  if (SOLO_)
    {
      gpu_to_limbs (kc.N, n, N);
      mpz_mul_2exp (x, N, 1);
      gpu_to_limbs (kc.N2, n, x);
    }

  uint32_t *gs, *gd, *gN;
  CK (cudaMalloc (&gs, s.size () * 4));
  CK (cudaMalloc (&gd, data.size () * 4));
  CK (cudaMalloc (&gN, n * 4));
  CK (cudaMemcpy (gs, s.data (), s.size () * 4, cudaMemcpyHostToDevice));
  CK (cudaMemcpy (gd, data.data (), data.size () * 4, cudaMemcpyHostToDevice));
  CK (cudaMemcpy (gN, Nl.data (), n * 4, cudaMemcpyHostToDevice));
  uint32_t gblocks = (curves * TPI_ + GPU_TPB - 1) / GPU_TPB;

  /* correctness: 200 bits, first and last few curves */
  const uint64_t cbits = 200;
  fn<<<gblocks, GPU_TPB>>> (gs, s_nbits, 0, cbits, gd, gN, np0, sigma0, TPI_,
                            NULL, NULL, kc);
  CK (cudaGetLastError ());
  std::vector<uint32_t> out (data.size ());
  CK (cudaMemcpy (out.data (), gd, out.size () * 4, cudaMemcpyDeviceToHost));
  int bad = 0;
  mpz_t v[4], g;
  for (int k = 0; k < 4; k++)
    mpz_init (v[k]);
  mpz_init (g);
  for (uint32_t i = 0; i < curves; i += (i < 4 ? 1 : curves / 7 + 1))
    {
      for (int k = 0; k < 4; k++)
        gpu_from_limbs (v[k], &data[(size_t) i * 4 * n + k * n], n);
      host_ladder (v[0], v[1], v[2], v[3], N, Rinv, inv32, sigma0 + i,
                   s.data (), s_nbits, 0, cbits);
      for (int k = 0; k < 4; k++)
        {
          gpu_from_limbs (g, &out[(size_t) i * 4 * n + k * n], n);
          mpz_mod (g, g, N);
          if (mpz_cmp (g, v[k]) != 0)
            bad++;
        }
    }
  printf ("check: %s\n", bad ? "FAIL" : "ok");

  cudaEvent_t e0, e1;
  CK (cudaEventCreate (&e0));
  CK (cudaEventCreate (&e1));
  fn<<<gblocks, GPU_TPB>>> (gs, s_nbits, 0, 16, gd, gN, np0, sigma0, TPI_,
                            NULL, NULL, kc);
  float best = 1e30f;
  for (int rep = 0; rep < 3; rep++)
    {
      CK (cudaEventRecord (e0));
      fn<<<gblocks, GPU_TPB>>> (gs, s_nbits, 1000, tbits, gd, gN, np0, sigma0,
                                TPI_, NULL, NULL, kc);
      CK (cudaEventRecord (e1));
      CK (cudaEventSynchronize (e1));
      float ms;
      CK (cudaEventElapsedTime (&ms, e0, e1));
      if (ms < best)
        best = ms;
    }
  double us_cb = best * 1e3 / ((double) tbits * curves);
  printf ("L=%d TPI=%d: %.4f ms/bit/batch, %.4g ns per curve-bit, "
          "%.4g modmul/s, eff %.1f%%\n", L_, TPI_, best / tbits, us_cb * 1e3,
          8.0 / (us_cb * 1e-6),
          100.0 * (8.0 / (us_cb * 1e-6)) * 4.0 * n * n
          / (46 * 64 * 1.965e9));
  return bad != 0;
}
