/* zn_lazy_bench.cu: the solo Z/N tree and transposed-evaluation level
   kernels (gpu_roots_solo.cuh, lazy sums) against GMP and against the
   previous solo kernels (rt_tree_body / rt_mp_body with one Montgomery
   product per term), and their times.

   nvcc -O3 -arch=sm_86 -std=c++17 -I.. -o zn_lazy_bench zn_lazy_bench.cu -lgmp
   ./zn_lazy_bench [count]     (count: outputs per timed level, 2^18) */

#include "../gpu_roots_solo.cuh"
#include "../gpu_common.cuh"
#include <gmp.h>
#include <vector>
#include <stdio.h>
#include <stdlib.h>

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
old_tree (uint32_t tpi, uint64_t count, uint32_t d,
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
old_mp (uint32_t tpi, uint64_t count, uint32_t half,
        const uint32_t * __restrict__ tv, const uint32_t * __restrict__ tree,
        uint32_t * __restrict__ out, uint32_t nl,
        const uint32_t * __restrict__ Ng, const uint32_t * __restrict__ R2g,
        uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_mp_body<L> (g, 1, count, half, tv, tree, out, nl, Ng, R2g, np0);
}

static gmp_randstate_t rs;
static int failures = 0;

static void
get (mpz_t r, const std::vector<uint32_t> &h, size_t i, uint32_t nl)
{
  mpz_import (r, nl, -1, 4, 0, 0, &h[i * nl]);
}

static bool
ok (const mpz_t got, mpz_t want, const mpz_t N, const mpz_t N2)
{
  mpz_mod (want, want, N);
  mpz_t g;
  mpz_init (g);
  mpz_mod (g, got, N);
  bool r = mpz_cmp (g, want) == 0 && mpz_cmp (got, N2) < 0;
  mpz_clear (g);
  return r;
}

template<class F>
static float
timeit (F f)
{
  cudaEvent_t a, b;
  cudaEventCreate (&a);
  cudaEventCreate (&b);
  f ();
  cudaEventRecord (a);
  const int reps = 5;
  for (int i = 0; i < reps; i++)
    f ();
  cudaEventRecord (b);
  cudaEventSynchronize (b);
  float ms;
  cudaEventElapsedTime (&ms, a, b);
  CUDA_CHECK (cudaGetLastError ());
  return ms / reps;
}

template<int L>
static void
run (int bits, uint64_t tcount)
{
  const uint32_t nl = (bits + 4 + 31) / 32;
  mpz_t N, N2, R, R2, a, e;
  mpz_inits (N, N2, R, R2, a, e, NULL);
  mpz_urandomb (N, rs, bits);
  mpz_setbit (N, bits - 1);
  mpz_setbit (N, 0);
  mpz_mul_2exp (N2, N, 1);
  mpz_set_ui (R, 0);
  mpz_setbit (R, 32 * L);
  mpz_mul (R2, R, R);
  mpz_mod (R2, R2, N);
  uint32_t h[2 * RT_SOLO_MAX_L] = { 0 };
  gpu_to_limbs (h, L, N);
  {
    uint32_t c = 0;
    for (int k = 0; k < RT_SOLO_MAX_L; k++)
      {
        uint32_t w = k < L ? h[k] : 0;
        h[RT_SOLO_MAX_L + k] = (w << 1) | c;
        c = w >> 31;
      }
  }
  CUDA_CHECK (cudaMemcpyToSymbol (rt_cN, h, sizeof (h)));
  std::vector<uint32_t> hr (L);
  gpu_to_limbs (hr.data (), L, R2);
  uint32_t *dR2;
  CUDA_CHECK (cudaMalloc (&dR2, L * 4));
  CUDA_CHECK (cudaMemcpy (dR2, hr.data (), L * 4, cudaMemcpyHostToDevice));
  const uint32_t np0 = gpu_find_np0 (N);

  /* correctness: 37 pairs / nodes (also partial warps) and 300 */
  int bad = 0;
  for (size_t pairs : { (size_t) 3, (size_t) 37, (size_t) 300 })
    for (uint32_t d = 1; d <= 128; d *= 2)
      {
        const size_t count = pairs * 2 * d;
        std::vector<uint32_t> in (count * nl), out (count * nl), mo (count * nl),
            tr (count * nl);
        std::vector<__mpz_struct> v (count), c (count);
        for (size_t i = 0; i < count; i++)
          {
            mpz_init (&v[i]);
            mpz_init (&c[i]);
            /* mostly random below 2N, some 2N - 1 */
            if (i % 7 == 3)
              mpz_sub_ui (&v[i], N2, 1);
            else
              mpz_urandomm (&v[i], rs, N2);
            if (i % 5 == 1)
              mpz_sub_ui (&c[i], N2, 1);
            else
              mpz_urandomm (&c[i], rs, N2);
            mpz_export (&in[i * nl], NULL, -1, 4, 0, 0, &v[i]);
            mpz_export (&tr[i * nl], NULL, -1, 4, 0, 0, &c[i]);
          }
        uint32_t *din, *dout, *dtr;
        CUDA_CHECK (cudaMalloc (&din, in.size () * 4));
        CUDA_CHECK (cudaMalloc (&dout, out.size () * 4));
        CUDA_CHECK (cudaMalloc (&dtr, tr.size () * 4));
        CUDA_CHECK (cudaMemcpy (din, in.data (), in.size () * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK (cudaMemcpy (dtr, tr.data (), tr.size () * 4, cudaMemcpyHostToDevice));
        rt_tree_lkernel<L><<<(count + 127) / 128, 128>>> (1, count, d, din, dout,
                                                        nl, NULL, dR2, np0);
        CUDA_CHECK (cudaDeviceSynchronize ());
        CUDA_CHECK (cudaMemcpy (out.data (), dout, out.size () * 4, cudaMemcpyDeviceToHost));
        for (size_t p = 0; p < pairs; p++)
          for (size_t k = 0; k < 2 * d; k++)
            {
              mpz_set_ui (e, 0);
              for (size_t i = 0; i < d; i++)
                if (k >= i && k - i < d)
                  mpz_addmul (e, &v[p * 2 * d + i], &v[p * 2 * d + d + k - i]);
              if (k >= d)
                {
                  mpz_add (e, e, &v[p * 2 * d + k - d]);
                  mpz_add (e, e, &v[p * 2 * d + d + k - d]);
                }
              get (a, out, p * 2 * d + k, nl);
              bad += !ok (a, e, N, N2);
            }
        const uint32_t half = d;
        rt_mp_lkernel<L><<<(count + 127) / 128, 128>>> (1, count, half, din,
                                                      dtr, dout, nl, NULL, dR2,
                                                      np0);
        CUDA_CHECK (cudaDeviceSynchronize ());
        CUDA_CHECK (cudaMemcpy (mo.data (), dout, mo.size () * 4, cudaMemcpyDeviceToHost));
        for (size_t nd = 0; nd < pairs; nd++)
          for (uint32_t r = 0; r < 2 * half; r++)
            {
              const uint32_t i = r % half;
              const size_t ch = nd * 2 * half + (r < half ? half : 0);
              mpz_set_ui (e, 0);
              for (uint32_t j = 0; j < half; j++)
                mpz_addmul (e, &c[ch + j], &v[nd * 2 * half + i + j]);
              mpz_add (e, e, &v[nd * 2 * half + half + i]);
              get (a, mo, nd * 2 * half + r, nl);
              bad += !ok (a, e, N, N2);
            }
        for (size_t i = 0; i < count; i++)
          {
            mpz_clear (&v[i]);
            mpz_clear (&c[i]);
          }
        cudaFree (din);
        cudaFree (dout);
        cudaFree (dtr);
      }
  failures += bad != 0;
  printf ("L %2d, %4d bits (nl %u): %s\n", L, bits, nl, bad ? "FAIL" : "ok");

  /* times, ns per output coefficient */
  if (tcount)
    {
      uint32_t *x, *y, *z;
      CUDA_CHECK (cudaMalloc (&x, tcount * nl * 4));
      CUDA_CHECK (cudaMalloc (&y, tcount * nl * 4));
      CUDA_CHECK (cudaMalloc (&z, tcount * nl * 4));
      CUDA_CHECK (cudaMemset (x, 0x11, tcount * nl * 4));
      CUDA_CHECK (cudaMemset (y, 0x22, tcount * nl * 4));
      const unsigned g = (unsigned) ((tcount + 127) / 128);
      printf ("   d:   tree old    new   x  |   mp old    new   x   (ns/coef)\n");
      for (uint32_t d = 1; d <= 64; d *= 2)
        {
          float to = timeit ([&] { old_tree<L><<<g, 128>>> (1, tcount, d, x, z, nl, NULL, dR2, np0); });
          float tn = timeit ([&] { rt_tree_lkernel<L><<<(g + 1) / 2, 128>>> (1, tcount, d, x, z, nl, NULL, dR2, np0); });
          float mo = timeit ([&] { old_mp<L><<<g, 128>>> (1, tcount, d, x, y, z, nl, NULL, dR2, np0); });
          float mn = timeit ([&] { rt_mp_lkernel<L><<<g, 128>>> (1, tcount, d, x, y, z, nl, NULL, dR2, np0); });
          const double s = 1e6 / tcount;
          printf ("  %2u: %8.3f %7.3f %4.2f | %7.3f %7.3f %4.2f\n", d, to * s,
                  tn * s, to / tn, mo * s, mn * s, mo / mn);
        }
      cudaFree (x);
      cudaFree (y);
      cudaFree (z);
    }
  cudaFree (dR2);
  mpz_clears (N, N2, R, R2, a, e, NULL);
}

int
main (int argc, char **argv)
{
  gmp_randinit_default (rs);
  gmp_randseed_ui (rs, 7);
  const uint64_t tc = argc > 1 ? strtoull (argv[1], NULL, 0) : (1u << 18);
  run<4> (100, 0);
  run<4> (124, 0);
  run<8> (220, 0);
  run<12> (380, 0);
  run<16> (508, 0);
  run<22> (665, tc);    /* c200: nl 21 */
  run<22> (700, 0);     /* nl 22, R/N = 16 */
  run<24> (764, 0);
  run<28> (892, 0);
  run<32> (997, tc);    /* c300: nl 32 */
  run<32> (1020, 0);
  printf ("%s\n", failures ? "FAILED" : "ALL OK");
  return failures != 0;
}
