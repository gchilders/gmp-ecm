/* sp_test.cu: the special-form Montgomery arithmetic of gpu_sp.cuh (F =
   2^nb -/+ 1) against GMP and against the generic product gm_mul /
   gm_sqr with modulus F (gpu_mont.cuh), solo L = 2..32, every s the
   kernels take (both fold-limb positions: ws = 0 and 1), both signs,
   schoolbook (L < 24) and Karatsuba (L >= 24) products and squarings
   (-DGPU_SP_KARA=8 tests Karatsuba from L 8).

   nvcc -O3 -arch=sm_86 -std=c++17 -I.. -o sp_test sp_test.cu -lgmp
   flock bench/.gpu.lock ./sp_test [count per case, default 4096]

   Checks per random pair (a, b) with a, b < 4F (squares: a < R/4):
     Y = a b / R mod F (congruence), 0 < Y <= a b / R + F (the lazy bound);
     Y equals the generic product's result bit for bit (F = 2^nb - 1:
     always; 2^nb + 1: except S_lo = 0, which random data never hits);
   plus edge operands (0, 1, F - 1, F, 2F - 1, 4F - 1, R/4 - 1, all-ones
   low limbs, values with S_lo mod 2^s = 0). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <gmp.h>
#include "gpu_sp.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf (stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString (e_)); exit (1); } } while (0)

/* out: 4 results per pair: sp mul, sp sqr(a), generic mul, generic sqr */
template<int L, int SGN, int WS>
__global__ void
sp_test_kernel (const uint32_t *in, uint32_t *out, uint32_t n, uint32_t sw,
                const uint32_t *F, uint32_t mp0)
{
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  uint32_t a[L], b[L], m[L], r[L];
  for (int k = 0; k < L; k++)
    {
      a[k] = in[(size_t) i * 2 * L + k];
      b[k] = in[(size_t) i * 2 * L + L + k];
      m[k] = F[k];
    }
  gm_group g;
  g.init (1);
  uint32_t *o = out + (size_t) i * 4 * L;
  sp_mul<L, SGN, WS> (r, a, b, sw);
  for (int k = 0; k < L; k++) o[k] = r[k];
  sp_sqr<L, SGN, WS> (r, a, sw);
  for (int k = 0; k < L; k++) o[L + k] = r[k];
  gm_mul<L, true> (g, r, a, b, m, mp0);
  for (int k = 0; k < L; k++) o[2 * L + k] = r[k];
  gm_sqr<L, true> (g, r, a, m, mp0);
  for (int k = 0; k < L; k++) o[3 * L + k] = r[k];
}

static gmp_randstate_t rs;
static long nfail = 0, ncheck = 0;

static void to_limbs (uint32_t *t, int n, const mpz_t v)
{
  memset (t, 0, 4 * n);
  size_t c;
  mpz_export (t, &c, -1, 4, 0, 0, v);
}
static void from_limbs (mpz_t v, const uint32_t *t, int n)
{
  mpz_import (v, n, -1, 4, 0, 0, t);
}

template<int L, int SGN, int WS>
static void run_case (uint32_t nb, int count)
{
  const int sgn = SGN;
  mpz_t F, R, Ri, a, b, y, z, w, lim, t;
  mpz_inits (F, R, Ri, a, b, y, z, w, lim, t, NULL);
  mpz_setbit (F, nb);
  if (sgn < 0) mpz_sub_ui (F, F, 1); else mpz_add_ui (F, F, 1);
  mpz_setbit (R, 32 * L);
  mpz_invert (Ri, R, F);
  /* mp0 = -F^-1 mod 2^32 */
  mpz_set_ui (t, 1);
  mpz_mul_2exp (t, t, 32);
  mpz_invert (w, F, t);
  mpz_sub (w, t, w);
  const uint32_t mp0 = (uint32_t) mpz_get_ui (w);
  const uint32_t sw = gpu_sp_word (nb, sgn, L);
  const uint32_t s = 32 * L - nb;
  std::vector<uint32_t> hin ((size_t) count * 2 * L), hout ((size_t) count * 4 * L);
  std::vector<uint32_t> hF (L);
  to_limbs (hF.data (), L, F);
  mpz_mul_2exp (lim, F, 2);                /* products: a, b < 4F */
  mpz_t q4; mpz_init (q4);
  mpz_tdiv_q_2exp (q4, R, 2);              /* squares: a < R/4 */
  for (int i = 0; i < count; i++)
    {
      int kind = i < 64 ? i % 16 : 99;
      switch (kind)
        {
        case 0: mpz_set_ui (a, 0); mpz_urandomm (b, rs, lim); break;
        case 1: mpz_set_ui (a, 1); mpz_set_ui (b, 1); break;
        case 2: mpz_sub_ui (a, F, 1); mpz_sub_ui (b, F, 1); break;
        case 3: mpz_set (a, F); mpz_urandomm (b, rs, lim); break;
        case 4: mpz_mul_2exp (a, F, 1); mpz_sub_ui (a, a, 1); mpz_set (b, a); break;
        case 5: mpz_sub_ui (a, lim, 1); mpz_sub_ui (b, lim, 1); break;
        case 6: mpz_sub_ui (a, q4, 1); mpz_set (b, a); break;
        case 7: /* low limbs all ones */
          mpz_set_ui (a, 1); mpz_mul_2exp (a, a, 32 * (L - 1)); mpz_sub_ui (a, a, 1);
          mpz_set (b, a); break;
        case 8: /* S_lo mod 2^s = 0: a = 2^s c */
          mpz_urandomb (a, rs, nb - 2); mpz_mul_2exp (a, a, s > 31 ? 31 : s);
          mpz_mod (a, a, lim); mpz_set_ui (b, 1); mpz_mul_2exp (b, b, s > 31 ? 0 : 0);
          mpz_set_ui (b, 1); break;
        case 9: mpz_set_ui (a, 1); mpz_mul_2exp (a, a, s); mpz_urandomm (b, rs, lim); break;
        case 10: /* S[L] = 0xffffffff: b = W^2, limb L-2 of a all ones */
          if (L >= 3)
            {
              mpz_urandomm (a, rs, lim);
              mpz_set_ui (t, 0xffffffffu); mpz_mul_2exp (t, t, 32 * (L - 2));
              mpz_ior (a, a, t); mpz_mod (a, a, lim);
              mpz_set_ui (b, 1); mpz_mul_2exp (b, b, 64);
              break;
            }
          mpz_set_ui (a, 3); mpz_set_ui (b, 5); break;
        default:
          mpz_urandomm (a, rs, lim);
          mpz_urandomm (b, rs, lim);
          if (i & 1) mpz_mod (a, a, F);
          break;
        }
      if (mpz_cmp (a, lim) >= 0) mpz_mod (a, a, lim);
      if (mpz_cmp (b, lim) >= 0) mpz_mod (b, b, lim);
      to_limbs (&hin[(size_t) i * 2 * L], L, a);
      to_limbs (&hin[(size_t) i * 2 * L + L], L, b);
    }
  uint32_t *din, *dout, *dF;
  CK (cudaMalloc (&din, hin.size () * 4));
  CK (cudaMalloc (&dout, hout.size () * 4));
  CK (cudaMalloc (&dF, L * 4));
  CK (cudaMemcpy (din, hin.data (), hin.size () * 4, cudaMemcpyHostToDevice));
  CK (cudaMemcpy (dF, hF.data (), L * 4, cudaMemcpyHostToDevice));
  sp_test_kernel<L, SGN, WS><<<(count + 127) / 128, 128>>> (din, dout, count, sw, dF, mp0);
  CK (cudaGetLastError ());
  CK (cudaMemcpy (hout.data (), dout, hout.size () * 4, cudaMemcpyDeviceToHost));
  CK (cudaFree (din)); CK (cudaFree (dout)); CK (cudaFree (dF));
  long bad = 0;
  for (int i = 0; i < count; i++)
    {
      from_limbs (a, &hin[(size_t) i * 2 * L], L);
      from_limbs (b, &hin[(size_t) i * 2 * L + L], L);
      for (int q = 0; q < 2; q++)
        {
          const uint32_t *o = &hout[(size_t) i * 4 * L];
          mpz_t &x = a; mpz_t &yy = q == 0 ? b : a;
          bool sq = q == 1;
          if (sq && mpz_cmp (a, q4) >= 0)
            continue;
          from_limbs (y, o + (sq ? L : 0), L);
          from_limbs (z, o + (sq ? 3 * L : 2 * L), L);
          /* congruence */
          mpz_mul (w, x, yy);
          mpz_mul (t, w, Ri);
          mpz_sub (t, t, y);
          mpz_mod (t, t, F);
          int ok = mpz_sgn (t) == 0;
          /* bound: y <= ab/R + F, i.e. y R <= ab + F R */
          mpz_mul (t, y, R);
          mpz_addmul (w, F, R);
          ok = ok && mpz_cmp (t, w) <= 0 && mpz_sgn (y) >= 0;
          /* bit-identical to the generic product (S_lo != 0) */
          mpz_mul (w, x, yy);
          mpz_tdiv_r_2exp (t, w, 32 * L);
          if (mpz_sgn (t) != 0 && mpz_cmp (y, z) != 0)
            ok = 0;
          ncheck++;
          if (!ok)
            {
              if (bad < 5)
                gmp_printf ("FAIL L=%d nb=%u sgn=%d WS=%d %s a=%Zx b=%Zx y=%Zx gen=%Zx\n",
                            L, nb, sgn, WS, sq ? "sqr" : "mul", x, yy, y, z);
              bad++;
            }
        }
    }
  nfail += bad;
  mpz_clears (F, R, Ri, a, b, y, z, w, lim, t, q4, NULL);
}

template<int L>
static void run_L (int count)
{
  /* every s: -1: 4..35, +1: 5..36 (nb >= 32) */
  int cases = 0;
  for (int sgn = -1; sgn <= 1; sgn += 2)
    for (uint32_t s = 4; s <= 36; s++)
      {
        if (32 * L < s + 32)
          continue;
        uint32_t nb = 32 * L - s;
        if (!gpu_sp_ok (nb, sgn, L))
          continue;
        cases++;
        if (sgn < 0)
          {
            if (s < 32) run_case<L, -1, 0> (nb, count); else run_case<L, -1, 1> (nb, count);
          }
        else
          {
            if (s < 32) run_case<L, 1, 0> (nb, count); else run_case<L, 1, 1> (nb, count);
          }
      }
  printf ("L=%d: %d (nb, sign) cases, failures so far %ld\n", L, cases, nfail);
  fflush (stdout);
}

template<int L, int H>
struct run_all {
  static void go (int count)
  {
    run_L<L> (count);
    if constexpr (L < H)
      run_all<L + 1, H>::go (count);
  }
};

int
main (int argc, char **argv)
{
  int count = argc > 1 ? atoi (argv[1]) : 4096;
  gmp_randinit_default (rs);
  gmp_randseed_ui (rs, 12345);
#ifndef SP_LO
#define SP_LO 2
#endif
#ifndef SP_HI
#define SP_HI 32
#endif
  run_all<SP_LO, SP_HI>::go (count);
  printf ("%ld checks, %ld failures: %s\n", ncheck, nfail, nfail ? "FAIL" : "ALL OK");
  return nfail != 0;
}
