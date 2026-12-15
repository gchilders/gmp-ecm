/* gpu_rns.cu: polynomials over Z/N in residue number system form on the GPU
   (see gpu_rns.h and gpu_dev/poly_stage2_design.md).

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

/* Small primes p < 2^30, so that lazy values in [0, 2p) and Montgomery
 * products of two of them (< 2p) fit 32 bits, as in gpu_ntt.cuh.  Every
 * bound below needs p < 2^30 (or very nearly), none has room for 31-bit
 * primes:
 * - butterflies: a + b and a - b + 2p of a, b in [0, 2p) are below 4p;
 * - Montgomery products of a, b < 2p: a b + m p < 4p^2 + 2^32 p fits 64
 *   bits, and the result (a b + m p) / 2^32 < p (4p / 2^32 + 1) is below 2p,
 *   only for 4p <= 2^32;
 * - Shoup products: any a < 2^32 gives [0, 2p) (2p <= 2^32 is enough, but
 *   their results go into the two above);
 * - k_from_z_mm, k_to_z_mm (cv_mac): products of a 32-bit word and a
 *   residue are below 2^62, so four of them and a folded part below 2^32
 *   fit 64 bits; with p < 2^31 only two would.  A sum of G such groups is
 *   lo + 2^32 hi with lo < 2^32, hi < 2^32 G;
 * - k_from_z_mm's two Montgomery steps on such a sum give [0, 2p) for
 *   G < p - 2 (G = ceil (NL / 4)); k_to_z_mm keeps hi / 2^32 < G (G =
 *   ceil (P / 4)) in 16 bits, for P < 2^18;
 * - the CRT estimate: t_i floor (2^63 / p_i) < 2^63 for any p.
 * 31-bit primes would take canonical values in [0, p) through every
 * butterfly and product, and a fold every two products, for about 3% fewer
 * primes (67 instead of 69 at 1024 bits).
 *
 * Z/N -> RNS: residue of a coefficient (limbs a_j) mod p is
 * sum_j a_j (2^(32j) mod p), accumulated in 96 bits and reduced once; for
 * many coefficients at once a matrix product (k_from_z_mm, with
 * 2^(32j + 64) mod p, the sum then times 2^-64 by Montgomery steps).
 *
 * RNS -> Z/N (explicit CRT): with M = prod p_i and M_i = M / p_i, the
 * convolution value x < M / 2 is sum_i t_i M_i - alpha M where
 * t_i = y_i M_i^-1 mod p_i and alpha = round (sum_i t_i / p_i) (fixed point,
 * units of 2^-48).  The estimate E = sum_i floor (t_i floor (2^63 / p_i)
 * / 2^15) is at most the exact sum times 2^48, and below it by less than
 * P (2^-32 + 2^-48) in units of 1; the exact sum is alpha + x / M, so
 * floor (E / 2^48 + 1/2) is alpha exactly when 0 <= x < M / 2.  That is
 * all the primes must give: M > 2^(K+1) Bn^2 for inputs below Bn (a
 * convolution value of length up to 2^K is below 2^K Bn^2).  Mod N we
 * compute
 * S = sum_i t_i A_i + alpha B with A_i = M_i 2^64 mod N, B = -M 2^64 mod N,
 * then (S + m N) / 2^64 with m = -S / N mod 2^64: congruent to x, and below
 * N (1 + P 2^30 / 2^64) < 2N.  The sums are again a matrix product
 * (k_to_z_mm), the carries and m one pass per coefficient.
 *
 * Transforms of length 2^lg: up to 2^base (base = min (K, 14)) one block
 * per row in shared memory (radix 8 passes; short rows many to a block),
 * decimation in frequency forward (natural in, bit-reversed out), in time
 * inverse.  Longer: four-step, len = R1 R2 with R2 = 2^13: transforms of
 * length R1 down the columns (stride R2) with the twiddle w^(k1 n2) folded
 * in, transforms of length R2 along the rows.  Columns of 2^8 .. 2^10
 * (lengths 2^21 .. 2^23, and 2^24 under rows of 2^14) in two passes,
 * each like the short ones' (k_ntt_c6; 1.75x as fast as the rows of 2^14,
 * strided columns and a twiddle pass that they had before).  The scaling of an inverse
 * transform is folded into its last pass.  Twiddles are Montgomery
 * multipliers (one word, times 2^32 mod p), each stage's contiguous; what
 * limits the in-block transforms on an A10 is mostly fetching them.
 *
 * Long products with too few primes (twisted transforms).  A length 2^lg
 * needs primes p = 1 mod 2^lg, and there are only so many below 2^30
 * (9 of order 2^23, 22 of 2^22, 58 of 2^21, 111 of 2^20), fewer than a
 * large N needs (45 at 664 bits, 69 at 1000).  With primes of order 2^K,
 * 8 <= K < lg, r = 2^T, T = lg - K <= RNS_TWMAX, the context still makes
 * cyclic convolutions of length 2^lg: Z[x] / (x^(2^lg) - 1) is
 * (Z[y] / (y^(2^K) - 1)) [x] / (x^r - y), y = x^r, so A = sum_(i<r) x^i
 * A_i (x^r) is r polynomials of the decimated coefficients, whose
 * transforms of length 2^K need only roots of order 2^K; at y = w^f the
 * product is that of two polynomials of degree < r mod x^r - w^f, r^2
 * products (k_mul_tw).  The transforms are the usual four-step ones of
 * length 2^lg with every twiddle index k of a stage (and the four-step
 * twiddle's n2) rounded down to a multiple of r: the stages of distance
 * >= r are then exactly the r interleaved transforms of length 2^K, and
 * those of distance < r have twiddle 1, a Walsh-Hadamard transform H of
 * each block of r entries, which k_mul_tw undoes (H H = r) and the
 * inverse transform's own H and scaling 2^-lg undo again; nothing else
 * changes (entries in the same places, inverse of the forward).  Not for
 * gpu_rns_corr_kept (no negmap at those lengths).  Cost: r Montgomery
 * products per entry instead of one in the pointwise product (folded into
 * the inverse's first rows pass, tw_load), the twiddles of the passes with
 * a stage of distance < r loaded instead of derived: within 1 % of the
 * ordinary transforms per product (gpu_dev/PERF_LOG.md, entry J).
 * GMPECM_RNS_TWIST=t forces them (primes of order 2^max (lg - t, 8)), =0
 * forbids them.
 *
 * Development switches (environment): GMPECM_RNS_RADIX2 (the radix-2
 * transforms, unfused), GMPECM_RNS_OLDCOLS (the four-step columns by
 * k_ntt_small), GMPECM_RNS_OLDFROMZMM (k_from_z_mm instead of k_from_z_p),
 * GMPECM_RNS_OLDFROMZ, GMPECM_RNS_OLDTOZ (the per-thread
 * conversions), GMPECM_RNS_OLDLONG (lengths 2^21 and up without k_ntt_c6),
 * GMPECM_RNS_C6MIN (k_ntt_c6 from 2^c columns), GMPECM_RNS_TWIST (above),
 * GMPECM_RNS_PROF (time the kernels). */

#include "gpu_rns.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <map>

#include <cuda.h>
#include "cudacommon.h"

/* GMPECM_RNS_PROF set: time each kind of kernel (synchronising), printed
   by gpu_rns_destroy */
enum { RP_FROM_Z, RP_TO_Z, RP_NTT, RP_MUL, RP_ZN, RP_COUNT };
static struct {
  int on = -1;
  double ms[RP_COUNT] = { 0 };
  long calls[RP_COUNT] = { 0 };
  double msl[RP_COUNT][32] = { { 0 } };   /* by log2 of the row length */
  int lg = 0;
  cudaEvent_t a, b;
} rns_prof;

static void
rp_begin ()
{
  if (rns_prof.on < 0)
    {
      rns_prof.on = getenv ("GMPECM_RNS_PROF") != NULL;
      if (rns_prof.on)
        {
          cudaEventCreate (&rns_prof.a);
          cudaEventCreate (&rns_prof.b);
        }
    }
  if (rns_prof.on)
    cudaEventRecord (rns_prof.a);
}

static void
rp_end (int cat)
{
  if (!rns_prof.on)
    return;
  float ms;
  cudaEventRecord (rns_prof.b);
  cudaEventSynchronize (rns_prof.b);
  cudaEventElapsedTime (&ms, rns_prof.a, rns_prof.b);
  rns_prof.ms[cat] += ms;
  rns_prof.calls[cat]++;
  rns_prof.msl[cat][rns_prof.lg & 31] += ms;
}

void
gpu_rns_prof_begin (void)
{
  rp_begin ();
}

void
gpu_rns_prof_end (void)
{
  rp_end (RP_ZN);
}

#define RNS_PLIM (1u << 30)

/* Twisted transforms (lengths 2^lg above 2^K, K the primes' 2-adic order,
   up to 2^(K + RNS_TWMAX)): see "Long products with too few primes" at the
   top. */
#define RNS_TWMAX 4

struct gpu_rns {
  int nl, K, P, base;
  size_t smem_max;                  /* shared memory a block can have */
  int KV;                           /* longest transform 2^KV (K + twist) */
  uint32_t *d_wsr[RNS_TWMAX + 1];   /* [P][2^base] for twist t = 1 .. KV-K:
                                       d_ws with each stage's index k
                                       rounded down to a multiple of 2^t */
  uint32_t *d_wsir[RNS_TWMAX + 1];  /* the same of d_wsi */
  uint32_t *d_tw;                   /* [P][RNS_TWMAX + 1]: entry t
                                       2^(32 - 2t) mod p */
  std::vector<uint32_t> p;          /* host copy of the primes */
  uint32_t *d_p, *d_pinv;           /* primes, -1/p mod 2^32 */
  uint32_t *d_ws, *d_wsi;           /* [P][2^base]: entry 2^s + k, k < 2^s,
                                       the twiddle w_b^(+-k 2^(base-1-s)) of
                                       stage s, times 2^32 mod p */
  uint2 *d_tlo, *d_tloi;            /* [P][2^base]: w^j (four-step, K > base) */
  uint2 *d_thi, *d_thii;            /* [P][2^(K-base)]: w^(2^base j) */
  int split, ncol;                  /* four-step lengths 2^(split+c), c <=
                                       ncol: column pass by k_ntt_cols */
  int ntc;                          /* tables in d_tc: min (ncol, 3) (longer
                                       columns: from tlo, thi) */
  uint32_t *d_tc, *d_tci;           /* [P][ntc][2^split]: entry j of table
                                       c - 1 w_(split+c)^(+-j) (w_l of order
                                       2^l) times 2^32 mod p */
  uint2 *d_sc;                      /* [P][K+1][2]: 2^-lg (2^32 if nmul) */
  uint2 *d_sct;                     /* the same times M_i^-1 mod p_i: the
                                       inverse transforms whose results go
                                       to to_z leave the CRT's t_i */
  uint32_t *d_pow;                  /* [NL][P]: 2^(32 j) mod p */
  uint32_t *d_pow64;                /* [NL][P]: 2^(32 j + 64) mod p */
  uint32_t *d_r64;                  /* [P]: 2^64 mod p */
  uint4 *d_rr;                      /* [P]: 2^32, 2^64 mod p, Shoup pairs */
  uint2 *d_minv;                    /* [P]: M_i^-1 mod p_i (Shoup) */
  unsigned long long *d_ip;         /* [P]: floor (2^63 / p_i) */
  uint32_t *d_A;                    /* [P][NL]: M_i 2^64 mod N */
  uint32_t *d_B;                    /* [NL]: -M 2^64 mod N */
  uint32_t *d_A4, *d_B4, *d_N4;     /* the same, rows of NL4 = NL rounded
                                       up to a multiple of 4 (zeros) */
  uint32_t *d_N;                    /* [NL] */
  uint32_t *d_N2;                   /* [NL]: 2N */
  unsigned long long ninv;          /* -1/N mod 2^64 */
  uint32_t *d_tmp;                  /* polymul scratch */
  size_t tmp_words;
  std::vector<uint32_t *> d_negmap; /* [K+1]: per length, see negmap () */
  std::vector<void *> dev;
};

/* ---- arithmetic mod p (p < 2^30) ------------------------------------- */

static __device__ __forceinline__ uint32_t
rns_shoup (uint32_t a, uint32_t w, uint32_t wsh, uint32_t p)
{
  return a * w - __umulhi (a, wsh) * p;    /* [0, 2p) for any a < 2^32 */
}

static __device__ __forceinline__ uint32_t
rns_red (uint32_t x, uint32_t m)
{
  return x >= m ? x - m : x;
}

/* a b / 2^32 mod p in [0, 2p), for a b < 4p^2 (a, b < 2p, or a < 4p and
   b < p): a b + m p < 4p^2 + 2^32 p fits 64 bits and the quotient is below
   p (4p / 2^32 + 1) < 2p */
static __device__ __forceinline__ uint32_t
rns_mont (uint32_t a, uint32_t b, uint32_t p, uint32_t pinv)
{
  uint64_t t = (uint64_t) a * b;
  uint32_t m = (uint32_t) t * pinv;
  return (uint32_t) ((t + (uint64_t) m * p) >> 32);
}

/* ---- conversions ------------------------------------------------------ */

#define RNS_CT 16   /* coefficients per thread in k_from_z */

/* One thread per (prime i, RNS_CT coefficients of a row), four
   coefficients at a time (one load of 2^(32j) mod p per four products).
   The 96-bit sum lo + 2^64 hi goes mod p by Shoup products with 2^32 and
   2^64 mod p (RR[i]: those and their Shoup factors).  Entry ONE_AT (>= C)
   is 1 (the leading coefficient of a monic polynomial), unless it is
   ~0. */
__global__ void
k_from_z (uint32_t *res, size_t rowlen, const uint32_t *a, size_t sa,
          size_t C, int B, int nl, int P, const uint32_t *pr,
          const uint32_t *pw, const uint4 *rr, size_t one_at)
{
  const int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= P)
    return;
  const uint32_t p = pr[i], p2 = 2 * p;
  const uint32_t one_sh = (uint32_t) ((1ull << 32) / p);
  const uint4 r = rr[i];
  const size_t c0 = (size_t) blockIdx.x * RNS_CT;
  const size_t c1 = c0 + RNS_CT < rowlen ? c0 + RNS_CT : rowlen;
  for (int b = blockIdx.z; b < B; b += gridDim.z)
  {
  uint32_t *row = res + ((size_t) b * P + i) * rowlen;
  for (size_t c = c0; c < c1; c += 4)
    {
      uint64_t lo[4] = { 0, 0, 0, 0 };
      uint32_t hi[4] = { 0, 0, 0, 0 };
      const uint32_t *ac = a + ((size_t) b * sa + c) * nl;
      if (c + 4 <= C)
        for (int j = 0; j < nl; j++)
          {
            const uint64_t w = pw[(size_t) j * P + i];
#pragma unroll
            for (int q = 0; q < 4; q++)
              {
                const uint64_t t = ac[(size_t) q * nl + j] * w;
                lo[q] += t;
                hi[q] += lo[q] < t;
              }
          }
      else if (c < C)
        for (int j = 0; j < nl; j++)
          {
            const uint64_t w = pw[(size_t) j * P + i];
            for (int q = 0; q < 4 && c + q < C; q++)
              {
                const uint64_t t = ac[(size_t) q * nl + j] * w;
                lo[q] += t;
                hi[q] += lo[q] < t;
              }
          }
      for (int q = 0; q < 4 && c + q < c1; q++)
        {
          uint32_t v = c + q == one_at;
          if (c + q < C)
            {
              const uint32_t x = rns_red (rns_shoup ((uint32_t) (lo[q] >> 32),
                                                     r.x, r.y, p)
                                          + rns_shoup (hi[q], r.z, r.w, p),
                                          p2);
              const uint32_t y = rns_shoup ((uint32_t) lo[q], 1, one_sh, p);
              v = rns_red (rns_red (x + y, p2), p);
            }
          row[c + q] = v;
        }
    }
  }
}

/* The conversions' matrix products, [rows x K] times [K x columns] through
   shared memory CV_TK at a time: CV_TM rows by TN = 8 RN columns per block
   of 32 x 8 threads, thread (tx, ty) rows tx + 32 q (q < 2) and columns
   ty + 8 r (r < RN), so a warp reads 32 consecutive words of the row tile
   and one 16-byte word (broadcast) of the column tile, laid out
   [k][ty][r] (r padded to RNP, a multiple of 4).  Products of a 32-bit
   word and a residue are below 2^62: four fit a 64-bit sum, which is
   folded into a 64-bit high part after every four (and after the last of
   the tile's KN), so at the end lo < 2^32 and the sum is lo + 2^32 hi
   (see the top for hi).  CV_TK = 32: one tile of 36 is no faster at
   NL = 33, and larger ones are slower. */
#define CV_TK 32
#define CV_TM 64
#define CV_QM 2

#define CV_RNP(RN) (((RN) + 3) & ~3)

template<int RN>
static __device__ __forceinline__ void
cv_mac (const uint32_t (*As)[CV_TM + 1],
        const uint32_t (*Ws)[8][CV_RNP (RN)], int kn, int tx, int ty,
        uint64_t (&lo)[CV_QM][RN], uint64_t (&hi)[CV_QM][RN])
{
  for (int k0 = 0; k0 < kn; k0 += 4)
    {
#pragma unroll
      for (int k = k0; k < k0 + 4; k++)
        if (k == k0 || k < kn)
        {
          uint32_t av[CV_QM], wv[CV_RNP (RN)];
#pragma unroll
          for (int q = 0; q < CV_QM; q++)
            av[q] = As[k][tx + 32 * q];
#pragma unroll
          for (int r = 0; r < CV_RNP (RN); r += 4)
            {
              const uint4 w4 = *(const uint4 *) &Ws[k][ty][r];
              wv[r] = w4.x;
              wv[r + 1] = w4.y;
              wv[r + 2] = w4.z;
              wv[r + 3] = w4.w;
            }
#pragma unroll
          for (int q = 0; q < CV_QM; q++)
#pragma unroll
            for (int r = 0; r < RN; r++)
              lo[q][r] += (uint64_t) av[q] * wv[r];
        }
#pragma unroll
      for (int q = 0; q < CV_QM; q++)
#pragma unroll
        for (int r = 0; r < RN; r++)
          {
            hi[q][r] += lo[q][r] >> 32;
            lo[q][r] &= 0xffffffffu;
          }
    }
}

/* Z/N -> RNS as a matrix product: [coefficients x NL limbs] times
   [NL x P] (2^(32 j + 64) mod p_i), CV_TM coefficients by 8 RN primes
   per block (cv_mac), then V = lo + 2^32 hi (lo < 2^32, hi < 2^32 G with
   G = ceil (NL / 4) groups of four products, each folded value below 2^32)
   times 2^-64 mod p by two Montgomery steps: u = hi + (lo + m p) / 2^32
   < 2^32 G + p + 1, then (u_lo + m' p) / 2^32 + u_hi < p + 1 + G + 1, in
   [0, 2p) for G < p - 2.  TOTAL = C B < 2^32 coefficients, coefficient x = b C + c
   (b, c from one 32-bit division per block row, kept in shared memory).
   Only entries c < C; the rest of each row by k_from_z_pad. */
template<int RN>
__global__ void __launch_bounds__ (256, 2)
k_from_z_mm (uint32_t *res, size_t rowlen, const uint32_t *a, size_t sa,
             uint32_t C, uint32_t total, int nl, int P, const uint32_t *pr,
             const uint32_t *pinv, const uint32_t *pw)
{
  constexpr int TN = 8 * RN;
  __shared__ uint32_t As[CV_TK][CV_TM + 1];
  __shared__ __align__ (16) uint32_t Ws[CV_TK][8][CV_RNP (RN)];
  __shared__ size_t aoff[CV_TM], roff[CV_TM];
  __shared__ uint32_t cp[TN], cpv[TN];
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
  const uint32_t x0 = blockIdx.x * CV_TM;
  const int nv = (int) min ((uint32_t) CV_TM, total - x0);
  const int i0 = blockIdx.y * TN;
  if (tid < nv)
    {
      const uint32_t x = x0 + tid, b = x / C, c = x - b * C;
      aoff[tid] = ((size_t) b * sa + c) * nl;
      roff[tid] = (size_t) b * P * rowlen + c;
    }
  else if (tid >= CV_TM && tid < CV_TM + TN && i0 + tid - CV_TM < P)
    {
      const int n = tid - CV_TM, i = i0 + n;
      cp[n] = pr[i];
      cpv[n] = pinv[i];
    }
  uint64_t lo[CV_QM][RN], hi[CV_QM][RN];
#pragma unroll
  for (int q = 0; q < CV_QM; q++)
#pragma unroll
    for (int r = 0; r < RN; r++)
      lo[q][r] = hi[q][r] = 0;
  for (int j0 = 0; j0 < nl; j0 += CV_TK)
    {
      __syncthreads ();
      /* As[k][m] = limb j0 + k of coefficient x0 + m (a warp reads one
         coefficient's limbs), Ws[k][n] = 2^(32 (j0 + k) + 64) mod
         p_(i0 + n) */
#pragma unroll
      for (int u = 0; u < CV_TK * CV_TM / 256; u++)
        {
          const int e = tid + 256 * u, m = e / CV_TK, k = e % CV_TK;
          As[k][m] = m < nv && j0 + k < nl ? a[aoff[m] + j0 + k] : 0;
        }
#pragma unroll
      for (int u = 0; u < (CV_TK * TN + 255) / 256; u++)
        {
          const int e = tid + 256 * u, k = e / TN, n = e % TN;
          if (CV_TK * TN % 256 == 0 || e < CV_TK * TN)
            Ws[k][n % 8][n / 8] = j0 + k < nl && i0 + n < P
                                  ? pw[(size_t) (j0 + k) * P + i0 + n] : 0;
        }
      __syncthreads ();
      cv_mac<RN> (As, Ws, min (CV_TK, nl - j0), tx, ty, lo, hi);
    }
#pragma unroll
  for (int r = 0; r < RN; r++)
    {
      const int n = ty + 8 * r;
      if (i0 + n >= P)
        continue;
      const uint32_t p = cp[n], pv = cpv[n];
      uint32_t *row = res + (size_t) (i0 + n) * rowlen;
#pragma unroll
      for (int q = 0; q < CV_QM; q++)
        {
          const int m = tx + 32 * q;
          if (m >= nv)
            continue;
          const uint32_t l = (uint32_t) lo[q][r];
          const uint64_t u = hi[q][r]
                             + (((uint64_t) (l * pv) * p + l) >> 32);
          const uint32_t ul = (uint32_t) u;
          const uint32_t y = (uint32_t) (u >> 32)
                             + (uint32_t) (((uint64_t) (ul * pv) * p + ul)
                                           >> 32);
          row[roff[m]] = rns_red (y, p);
        }
    }
}

/* one word global -> shared without registers (cp.async on sm_80 and up) */
static __device__ __forceinline__ void
cv_cp4 (uint32_t *dst, const uint32_t *src)
{
#if __CUDA_ARCH__ >= 800
  const unsigned sa = (unsigned) __cvta_generic_to_shared (dst);
  asm volatile ("cp.async.ca.shared.global [%0], [%1], 4;"
                :: "r" (sa), "l" (src) : "memory");
#else
  *dst = *src;
#endif
}

static __device__ __forceinline__ void
cv_commit ()
{
#if __CUDA_ARCH__ >= 800
  asm volatile ("cp.async.commit_group;" ::: "memory");
#endif
}

static __device__ __forceinline__ void
cv_wait1 ()
{
#if __CUDA_ARCH__ >= 800
  asm volatile ("cp.async.wait_group 1;" ::: "memory");
#endif
}

/* Z/N -> RNS for NL <= CV_TK and P <= 8 RN (one tile of primes, one of
   limbs): persistent blocks, each loops over tiles of CV_TM coefficients
   (tile t, t + gridDim.x, ...).  The constants 2^(32 j + 64) mod p stay in
   shared memory for the whole block; a coefficient tile is copied into a
   second buffer (cp.async, as one contiguous run of NV NL words when its
   coefficients are those of one polynomial) while the products of the
   previous one are summed (cv_mac), and the residues are reduced and
   stored as in k_from_z_mm. */
template<int RN>
__global__ void __launch_bounds__ (256, 2)
k_from_z_p (uint32_t *res, size_t rowlen, const uint32_t *a, size_t sa,
            uint32_t C, uint32_t total, int nl, int P, const uint32_t *pr,
            const uint32_t *pinv, const uint32_t *pw)
{
  constexpr int TN = 8 * RN;
  __shared__ uint32_t As[2][CV_TK][CV_TM + 1];
  __shared__ __align__ (16) uint32_t Ws[CV_TK][8][CV_RNP (RN)];
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
  const uint32_t ntiles = (total + CV_TM - 1) / CV_TM;
  const float rcp = 1.0f / nl;
  for (int e = tid; e < CV_TK * TN; e += 256)
    {
      const int k = e / TN, n = e % TN;
      Ws[k][n % 8][n / 8] = k < nl && n < P ? pw[(size_t) k * P + n] : 0;
    }
  /* start the copy of tile T into buffer BUF */
  auto issue = [&] (uint32_t t, int buf)
    {
      if (t < ntiles)
        {
          const uint32_t x0 = t * CV_TM;
          const int nv = (int) min ((uint32_t) CV_TM, total - x0);
          const uint32_t b0 = x0 / C, c0 = x0 - b0 * C;
          const bool flat = (x0 + nv - 1) / C == b0;
          const uint32_t *src = a + ((size_t) b0 * sa + c0) * nl;
          for (int f = tid; f < nv * nl; f += 256)
            {
              const int m = (int) ((f + 0.5f) * rcp), k = f - m * nl;
              const uint32_t *s = src + f;
              if (!flat)
                {
                  const uint32_t x = x0 + m, b = x / C, c = x - b * C;
                  s = a + ((size_t) b * sa + c) * nl + k;
                }
              cv_cp4 (&As[buf][k][m], s);
            }
        }
      cv_commit ();
    };
  int buf = 0;
  issue (blockIdx.x, 0);
  for (uint32_t t = blockIdx.x; t < ntiles; t += gridDim.x, buf ^= 1)
    {
      issue (t + gridDim.x, buf ^ 1);
      cv_wait1 ();
      __syncthreads ();
      uint64_t lo[CV_QM][RN], hi[CV_QM][RN];
#pragma unroll
      for (int q = 0; q < CV_QM; q++)
#pragma unroll
        for (int r = 0; r < RN; r++)
          lo[q][r] = hi[q][r] = 0;
      cv_mac<RN> (As[buf], Ws, nl, tx, ty, lo, hi);
      const uint32_t x0 = t * CV_TM;
      const int nv = (int) min ((uint32_t) CV_TM, total - x0);
#pragma unroll
      for (int q = 0; q < CV_QM; q++)
        {
          const int m = tx + 32 * q;
          if (m >= nv)
            continue;
          const uint32_t x = x0 + m, b = x / C, c = x - b * C;
          uint32_t *row = res + (size_t) b * P * rowlen + c;
#pragma unroll
          for (int r = 0; r < RN; r++)
            {
              const int n = ty + 8 * r;
              if (n >= P)
                continue;
              const uint32_t p = pr[n], pv = pinv[n];
              const uint32_t l = (uint32_t) lo[q][r];
              const uint64_t u = hi[q][r]
                                 + (((uint64_t) (l * pv) * p + l) >> 32);
              const uint32_t ul = (uint32_t) u;
              const uint32_t y = (uint32_t) (u >> 32)
                                 + (uint32_t) (((uint64_t) (ul * pv) * p + ul)
                                               >> 32);
              row[(size_t) n * rowlen] = rns_red (y, p);
            }
        }
      __syncthreads ();
    }
}

/* entries C .. ROWLEN-1 of the B P rows: 0, or 1 at ONE_AT */
__global__ void
k_from_z_pad (uint32_t *res, size_t rowlen, size_t C, size_t rows,
              size_t one_at)
{
  const size_t w = rowlen - C;
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
       x < rows * w; x += (size_t) gridDim.x * blockDim.x)
    {
      const size_t c = C + x % w;
      res[(x / w) * rowlen + c] = c == one_at;
    }
}

/* t_i = y M_i^-1 mod p (canonical), of y - 1 if SUB; with PRE, y is
   already y' M_i^-1 (see d_sct) and t_i = y - SUB M_i^-1 */
static __device__ __forceinline__ uint32_t
rns_tval (uint32_t y, bool sub, int pre, uint2 mi, uint32_t p)
{
  if (pre)
    return !sub ? y : y >= mi.x ? y - mi.x : y + p - mi.x;
  if (sub)
    y = y == 0 ? p - 1 : y - 1;
  return rns_red (rns_shoup (y, mi.x, mi.y, p), p);
}

/* one block per (coefficient, polynomial); shared: col_lo[NL] (u64),
   col_hi[NL], s[NL + 3], t[P] */
__global__ void
k_to_z (uint32_t *a, size_t sc, const uint32_t *res, size_t rowlen, int B,
        int nl, int P, const uint32_t *pr, const uint2 *minv,
        const unsigned long long *ip, const uint32_t *A, const uint32_t *Bm,
        const uint32_t *N, unsigned long long ninv, int sub1, int pre)
{
  extern __shared__ unsigned long long shq[];
  __shared__ unsigned long long asum;
  unsigned long long *clo = shq;
  uint32_t *chi = (uint32_t *) (clo + nl);
  uint32_t *s = chi + nl;
  uint32_t *t = s + nl + 3;
  const size_t c = blockIdx.x;
  for (int b = blockIdx.y; b < B; b += gridDim.y)
  {
  if (threadIdx.x == 0)
    asum = 0;
  __syncthreads ();
  unsigned long long part = 0;
  for (int i = threadIdx.x; i < P; i += blockDim.x)
    {
      const uint32_t p = pr[i];
      const uint32_t y = res[((size_t) b * P + i) * rowlen + c];
      const uint32_t ti = rns_tval (y, sub1 && c == 0, pre, minv[i], p);
      t[i] = ti;
      part += ((unsigned long long) ti * ip[i]) >> 15;
    }
  atomicAdd (&asum, part);
  __syncthreads ();
  const uint32_t alpha = (uint32_t) ((asum + (1ull << 47)) >> 48);

  for (int w = threadIdx.x; w < nl; w += blockDim.x)
    {
      uint64_t lo = (uint64_t) alpha * Bm[w];
      uint32_t hi = 0;
      for (int i = 0; i < P; i++)
        {
          const uint64_t m = (uint64_t) t[i] * A[(size_t) i * nl + w];
          lo += m;
          hi += lo < m;
        }
      clo[w] = lo;
      chi[w] = hi;
    }
  __syncthreads ();

  if (threadIdx.x == 0)
    {
      /* S into s[0 .. nl+2] */
      uint64_t carry = 0;
      for (int w = 0; w < nl + 3; w++)
        {
          const uint64_t cl = w < nl ? clo[w] : 0;
          const uint32_t ch = w < nl ? chi[w] : 0;
          const uint64_t vl = cl + carry;
          const uint32_t vh = ch + (vl < carry);
          s[w] = (uint32_t) vl;
          carry = (vl >> 32) | ((uint64_t) vh << 32);
        }
      /* (S + m N) / 2^64 */
      const uint64_t m = ((uint64_t) s[0] | ((uint64_t) s[1] << 32)) * ninv;
      for (int h = 0; h < 2; h++)
        {
          const uint32_t mh = (uint32_t) (m >> (32 * h));
          uint64_t cy = 0;
          for (int j = 0; j < nl; j++)
            {
              const uint64_t v = (uint64_t) mh * N[j] + s[h + j] + cy;
              s[h + j] = (uint32_t) v;
              cy = v >> 32;
            }
          for (int j = h + nl; j < nl + 3 && cy; j++)
            {
              const uint64_t v = (uint64_t) s[j] + cy;
              s[j] = (uint32_t) v;
              cy = v >> 32;
            }
        }
      uint32_t *out = a + ((size_t) b * sc + c) * nl;
      for (int j = 0; j < nl; j++)
        out[j] = s[j + 2];
    }
  __syncthreads ();
  }
}

/* The same, one thread per (coefficient, polynomial) (blocks of TB
   threads; shared: t[P][TB]): the columns of S + m N are summed four limbs
   at a time (one 16-byte load of A per residue), low to high, with the
   carry folded in, so the digits come out in order.  m = -S / N mod 2^64
   only needs the two low digits of S: columns 0 and 1 are kept, m
   computed, then added in.  A4, B4, N4: rows of NL4 limbs.  SUB1: minus 1
   at coefficient 0 (see gpu_rns_conv_monic). */
__global__ void
k_to_z_t (uint32_t *a, size_t sc, const uint32_t *res, size_t rowlen,
          size_t C, int B, int nl, int P, const uint32_t *pr,
          const uint2 *minv, const unsigned long long *ip, const uint32_t *A4,
          const uint32_t *B4, const uint32_t *N4, unsigned long long ninv,
          int sub1, int pre)
{
  extern __shared__ uint32_t tsh[];
  const int T = blockDim.x, tid = threadIdx.x;
  const int nl4 = (nl + 3) & ~3;
  const size_t total = (size_t) B * C;
  const size_t x = (size_t) blockIdx.x * T + tid;
  if (x >= total)
    return;
  const size_t b = x / C, c = x % C;
  unsigned long long asum = 0;
  for (int i = 0; i < P; i++)
    {
      const uint32_t p = pr[i];
      const uint32_t y = res[((size_t) b * P + i) * rowlen + c];
      const uint32_t ti = rns_tval (y, sub1 && c == 0, pre, minv[i], p);
      tsh[i * T + tid] = ti;
      asum += ((unsigned long long) ti * ip[i]) >> 15;
    }
  const uint32_t alpha = (uint32_t) ((asum + (1ull << 47)) >> 48);
  uint32_t *out = a + ((size_t) b * sc + c) * nl;

  uint64_t l0 = 0, carry = 0;
  uint32_t h0 = 0, mlo = 0, mhi = 0;
  for (int w0 = 0; w0 < nl + 2; w0 += 4)
    {
      uint64_t lo[4];
      uint32_t hi[4];
      if (w0 < nl4)
        {
          const uint4 bb = *(const uint4 *) (B4 + w0);
          lo[0] = (uint64_t) alpha * bb.x;
          lo[1] = (uint64_t) alpha * bb.y;
          lo[2] = (uint64_t) alpha * bb.z;
          lo[3] = (uint64_t) alpha * bb.w;
          hi[0] = hi[1] = hi[2] = hi[3] = 0;
          for (int i = 0; i < P; i++)
            {
              const uint64_t t = tsh[i * T + tid];
              const uint4 aa = *(const uint4 *) (A4 + (size_t) i * nl4 + w0);
              uint64_t m;
              m = t * aa.x; lo[0] += m; hi[0] += lo[0] < m;
              m = t * aa.y; lo[1] += m; hi[1] += lo[1] < m;
              m = t * aa.z; lo[2] += m; hi[2] += lo[2] < m;
              m = t * aa.w; lo[3] += m; hi[3] += lo[3] < m;
            }
        }
      else
        for (int q = 0; q < 4; q++)
          lo[q] = 0, hi[q] = 0;
#pragma unroll
      for (int q = 0; q < 4; q++)
        {
          const int w = w0 + q;
          if (w >= nl + 2)
            break;
          uint64_t v = lo[q];
          uint32_t vh = hi[q];
          if (w == 0)
            {
              l0 = v;
              h0 = vh;
              continue;
            }
          if (w == 1)
            {
              /* the two low digits of S, then m, then columns 0 and 1 of
                 S + m N (whose digits are 0) */
              const uint64_t cy = (l0 >> 32) | ((uint64_t) h0 << 32);
              const uint64_t slo = (uint32_t) l0
                                   | ((uint64_t) (uint32_t) (v + cy) << 32);
              const uint64_t m = slo * ninv;
              mlo = (uint32_t) m;
              mhi = (uint32_t) (m >> 32);
              uint64_t t = (uint64_t) mlo * N4[0];
              l0 += t;
              h0 += l0 < t;
              carry = (l0 >> 32) | ((uint64_t) h0 << 32);
              t = (uint64_t) mlo * N4[1];
              v += t;
              vh += v < t;
              t = (uint64_t) mhi * N4[0];
              v += t;
              vh += v < t;
              v += carry;
              vh += v < carry;
              carry = (v >> 32) | ((uint64_t) vh << 32);
              continue;
            }
          uint64_t t;
          if (w < nl4)
            {
              t = (uint64_t) mlo * N4[w];
              v += t;
              vh += v < t;
            }
          if (w - 1 < nl4)
            {
              t = (uint64_t) mhi * N4[w - 1];
              v += t;
              vh += v < t;
            }
          v += carry;
          vh += v < carry;
          out[w - 2] = (uint32_t) v;
          carry = (v >> 32) | ((uint64_t) vh << 32);
        }
    }
}

/* The same as a matrix product: [coefficients x P] (t) times [P x NL4]
   (A4), CV_TM coefficients by TN = 8 RN limb columns at a time (cv_mac),
   the t_i of CV_TK primes at a time (from the residues in the block, or
   the residues themselves with PRE: the inverse transforms' last pass
   already multiplied them by M_i^-1, see d_sct) and alpha with the first
   column block.  Column blocks only where A4 has columns (w0 < NL4); the
   at most two columns above (m N's top and the carry) in the last
   block's tail.  After each block the columns are added, low to high,
   into the words of S + alpha B + m N (m from columns 0 and 1) by four
   threads per coefficient (lanes 4c + k, segment k = columns k SEG ..
   k SEG + SEG - 1, SEG = TN / 4), each with a carry in of 0; then the
   carry into each segment: segment k's carry out for a carry in CIN <
   2^64 is its own carry plus 1 when its words D and CIN overflow, i.e.
   when the low two words of D plus CIN do and the others are all ones
   (three rounds of shuffles).  The words go out through shared memory
   (coalesced).  TOTAL = C B < 2^32 coefficients.  Before: one thread per
   coefficient for the whole column block, the conversion in the kernel
   and columns up to NL + 2 (RN 5 at 32 limbs): 1.47 -> 1.00 ms at 997
   bits, 1.42 -> 1.14 ms at 664 bits (2^19 / 2^20 coefficients). */
#define TZ_MINB(RN) ((RN) <= 2 ? 4 : (RN) <= 5 ? 3 : 2)
/* Y != NULL: to_z adds Y (numbers below 2N, item b's coefficient c at Y +
   ((b >> SHIFT) SY + c) NL) and reduces below 2N (gpu_rns.h) */
template<int RN>
__global__ void __launch_bounds__ (256, TZ_MINB (RN))
k_to_z_mm (uint32_t *a, size_t sc, const uint32_t *res, size_t rowlen,
           uint32_t C, uint32_t total, int nl, int P, const uint32_t *pr,
           const uint2 *minv, const unsigned long long *ip,
           const uint32_t *A4, const uint32_t *B4, const uint32_t *N4,
           unsigned long long ninv, int sub1, int pre, gpu_rns_add ad,
           const uint32_t *N2)
{
  constexpr int TN = 8 * RN, RNP = CV_RNP (RN), SEG = TN / 4, CS = TN + 3;
  /* the products' tiles Ts, Ws, then the column sums lo + 2^32 (Cm +
     2^32 Ch) (Ch < 2^16: P < 2^18 four-term groups, each below 2^32), CS
     columns per coefficient (TN, the tail, odd: no bank conflicts) */
  constexpr int MW = CV_TK * (CV_TM + 1) + CV_TK * 8 * RNP;
  constexpr int DW = 2 * CV_TM * CS + (CV_TM * CS + 1) / 2;
  constexpr int NW = (CV_TK * TN + 255) / 256;
  __shared__ __align__ (16) uint32_t sh[MW > DW ? MW : DW];
  __shared__ size_t ooff[CV_TM], yoff[CV_TM];
  __shared__ unsigned long long asum[4][CV_TM];
  uint32_t (*Ts)[CV_TM + 1] = (uint32_t (*)[CV_TM + 1]) sh;
  uint32_t (*Ws)[8][RNP] = (uint32_t (*)[8][RNP]) (sh + CV_TK * (CV_TM + 1));
  uint32_t (*Cl)[CS] = (uint32_t (*)[CS]) sh;
  uint32_t (*Cm)[CS] = Cl + CV_TM;
  uint16_t (*Ch)[CS] = (uint16_t (*)[CS]) (Cm + CV_TM);
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
  const int nl4 = (nl + 3) & ~3;
  const uint32_t x0 = blockIdx.x * CV_TM;
  const int nv = (int) min ((uint32_t) CV_TM, total - x0);
  /* T tiles: thread does coefficient tm, primes tk + 4 u */
  const int tm = tid % CV_TM, tk = tid / CV_TM;
  size_t roff = 0;
  bool cz = false;
  if (tm < nv)
    {
      const uint32_t x = x0 + tm, b = x / C, c = x - b * C;
      roff = (size_t) b * P * rowlen + c;
      cz = sub1 && c == 0;
      if (tk == 0)
        ooff[tm] = ((size_t) b * sc + c) * nl;
      else if (tk == 1 && ad.y != NULL)
        yoff[tm] = ((size_t) (b >> ad.shift) * ad.sy + c) * nl;
    }
  unsigned long long apart = 0;
  /* the column pass: coefficient c, segment sk */
  const int c = tid >> 2, sk = tid & 3, n0 = sk * SEG;
  uint32_t alpha = 0, mlo = 0, mhi = 0;
  uint64_t bc = 0;              /* carry into the column block (sk 0) */
  for (int w0 = 0; w0 < nl4; w0 += TN)
    {
      const bool last = w0 + TN >= nl4;
      uint64_t lo[CV_QM][RN], hi[CV_QM][RN];
#pragma unroll
      for (int q = 0; q < CV_QM; q++)
#pragma unroll
        for (int r = 0; r < RN; r++)
          lo[q][r] = hi[q][r] = 0;
      for (int i0 = 0; i0 < P; i0 += CV_TK)
        {
          uint32_t yv[CV_TK / 4], wv[NW];
#pragma unroll
          for (int u = 0; u < CV_TK / 4; u++)
            {
              const int i = i0 + tk + 4 * u;
              yv[u] = tm < nv && i < P ? res[roff + (size_t) i * rowlen] : 0;
            }
#pragma unroll
          for (int u = 0; u < NW; u++)
            {
              const int e = tid + 256 * u, k = e / TN, n = e % TN;
              wv[u] = (CV_TK * TN % 256 == 0 || e < CV_TK * TN)
                      && i0 + k < P && w0 + n < nl4
                      ? A4[(size_t) (i0 + k) * nl4 + w0 + n] : 0;
            }
          __syncthreads ();
#pragma unroll
          for (int u = 0; u < CV_TK / 4; u++)
            {
              const int k = tk + 4 * u, i = i0 + k;
              uint32_t t = 0;
              if (tm < nv && i < P)
                {
                  t = rns_tval (yv[u], cz, pre, minv[i], pr[i]);
                  if (w0 == 0)
                    apart += ((unsigned long long) t * ip[i]) >> 15;
                }
              Ts[k][tm] = t;
            }
#pragma unroll
          for (int u = 0; u < NW; u++)
            {
              const int e = tid + 256 * u, k = e / TN, n = e % TN;
              if (CV_TK * TN % 256 == 0 || e < CV_TK * TN)
                Ws[k][n % 8][n / 8] = wv[u];
            }
          __syncthreads ();
          cv_mac<RN> (Ts, Ws, min (CV_TK, P - i0), tx, ty, lo, hi);
        }
      __syncthreads ();
      if (w0 == 0)
        asum[tk][tm] = apart;
#pragma unroll
      for (int q = 0; q < CV_QM; q++)
#pragma unroll
        for (int r = 0; r < RN; r++)
          {
            Cl[tx + 32 * q][ty + 8 * r] = (uint32_t) lo[q][r];
            Cm[tx + 32 * q][ty + 8 * r] = (uint32_t) hi[q][r];
            Ch[tx + 32 * q][ty + 8 * r] = (uint16_t) (hi[q][r] >> 32);
          }
      __syncthreads ();
      if (ad.y != NULL)
        {
          /* + Y 2^64: limb j of Y into column j + 2 (coalesced loads; Ch
             stays below 2^16 for P < 2^17) */
          for (int m = ty; m < nv; m += 8)
            for (int n = tx; n < TN; n += 32)
              {
                const int w = w0 + n;
                if (w >= 2 && w - 2 < nl)
                  {
                    const uint64_t y = ad.y[yoff[m] + w - 2];
                    const uint64_t v = (Cl[m][n] | ((uint64_t) Cm[m][n] << 32))
                                       + y;
                    Cl[m][n] = (uint32_t) v;
                    Cm[m][n] = (uint32_t) (v >> 32);
                    Ch[m][n] += v < y;
                  }
              }
          __syncthreads ();
        }
      if (w0 == 0)
        {
          alpha = (uint32_t) ((asum[0][c] + asum[1][c] + asum[2][c]
                               + asum[3][c] + (1ull << 47)) >> 48);
          /* m from the two low words of S + alpha B */
          uint64_t v0 = Cl[c][0] | ((uint64_t) Cm[c][0] << 32);
          uint64_t h0 = Ch[c][0];
          uint64_t t = (uint64_t) alpha * B4[0];
          v0 += t;
          h0 += v0 < t;
          uint64_t v1 = Cl[c][1] | ((uint64_t) Cm[c][1] << 32);
          v1 += (uint64_t) alpha * B4[1];
          const uint64_t cy = (v0 >> 32) | (h0 << 32);
          const uint64_t slo = (uint32_t) v0
                               | ((uint64_t) (uint32_t) (v1 + cy) << 32);
          const uint64_t m = slo * ninv;
          mlo = (uint32_t) m;
          mhi = (uint32_t) (m >> 32);
        }
      uint64_t carry = 0, dlo = 0;
      bool ones = true;
#pragma unroll
      for (int j = 0; j < SEG; j++)
        {
          const int n = n0 + j, w = w0 + n;
          uint64_t v = Cl[c][n] | ((uint64_t) Cm[c][n] << 32);
          uint64_t vh = Ch[c][n];
          uint64_t t;
          if (w < nl4)
            {
              t = (uint64_t) alpha * B4[w];
              v += t;
              vh += v < t;
              t = (uint64_t) mlo * N4[w];
              v += t;
              vh += v < t;
            }
          if (w >= 1 && w - 1 < nl4)
            {
              t = (uint64_t) mhi * N4[w - 1];
              v += t;
              vh += v < t;
            }
          v += carry;
          vh += v < carry;
          const uint32_t d = (uint32_t) v;
          if (w >= 2)       /* columns 0 and 1 (words 0) are m's input */
            Cl[c][n] = d;
          if (j == 0)
            dlo = d;
          else if (j == 1)
            dlo |= (uint64_t) d << 32;
          else
            ones &= d == 0xffffffffu;
          carry = (v >> 32) | (vh << 32);
        }
      /* the carry into each segment: round r makes segment r + 1's */
      uint64_t cin = sk == 0 ? bc : 0;
#pragma unroll
      for (int r = 0; r < 3; r++)
        {
          const uint64_t co = carry + (dlo + cin < cin && ones);
          const uint64_t up = __shfl_up_sync (0xffffffffu, co, 1, 4);
          if (sk > 0)
            cin = up;
        }
      if (cin != 0)
        {
          uint64_t s = (uint64_t) Cl[c][n0] + (uint32_t) cin;
          Cl[c][n0] = (uint32_t) s;
          s = (s >> 32) + (uint64_t) Cl[c][n0 + 1] + (uint32_t) (cin >> 32);
          Cl[c][n0 + 1] = (uint32_t) s;
          uint32_t cy = (uint32_t) (s >> 32);
#pragma unroll
          for (int j = 2; j < SEG; j++)
            {
              const uint32_t d = Cl[c][n0 + j] + cy;
              cy = cy && d == 0;
              Cl[c][n0 + j] = d;
            }
        }
      uint64_t co = carry + (dlo + cin < cin && ones);
      if (last && sk == 3)
        /* the columns above A4's (at most two: NL + 2 <= NL4 + 2) */
        for (int w = w0 + TN; w < nl + 2; w++)
          {
            uint64_t v = co, vh = 0, t;
            if (w - 1 < nl4)
              {
                t = (uint64_t) mhi * N4[w - 1];
                v += t;
                vh += v < t;
              }
            if (ad.y != NULL && w - 2 < nl)
              {
                t = ad.y[yoff[c] + w - 2];
                v += t;
                vh += v < t;
              }
            Cl[c][w - w0] = (uint32_t) v;
            co = (v >> 32) | (vh << 32);
          }
      bc = __shfl_sync (0xffffffffu, co, (tid & 31) | 3);
      if (ad.y != NULL)
        {
          /* one column block (the host checks): the sum is below 4N, words
             2 .. NL + 1 of Cl; minus 2N if not below it, the borrows of
             the four segments of limbs resolved as the carries above */
          __syncwarp ();
          const int q = (nl + 3) / 4, j0 = min (nl, sk * q);
          const int j1 = min (nl, j0 + q);
          uint32_t bo = 0;
          bool z = true;
          for (int j = j0; j < j1; j++)
            {
              const uint64_t d = (uint64_t) Cl[c][j + 2] - N2[j] - bo;
              bo = (uint32_t) (d >> 63);
              z &= (uint32_t) d == 0;
            }
          uint32_t bin = 0;
#pragma unroll
          for (int r = 0; r < 3; r++)
            {
              const uint32_t up = __shfl_up_sync (0xffffffffu,
                                                  bo | (bin & z), 1, 4);
              if (sk > 0)
                bin = up;
            }
          if (__shfl_sync (0xffffffffu, bo | (bin & z), (tid & 31) | 3) == 0)
            for (int j = j0; j < j1; j++)
              {
                const uint64_t d = (uint64_t) Cl[c][j + 2] - N2[j] - bin;
                Cl[c][j + 2] = (uint32_t) d;
                bin = (uint32_t) (d >> 63);
              }
        }
      __syncthreads ();
      /* words w - 2 of the columns w0 <= w < w0 + TN (+ 2) */
      const int s0 = max (0, 2 - w0);
      const int s1 = min (last ? TN + 2 : TN, nl + 2 - w0);
      for (int m = ty; m < nv; m += 8)
        for (int n = s0 + tx; n < s1; n += 32)
          a[ooff[m] + w0 + n - 2] = Cl[m][n];
    }
}

/* ---- transforms ------------------------------------------------------- */

/* Transform sub-sequences of length 2^mlg (<= 2^base) of each row: number
   q = blockIdx.x has its elements at q * qstep + e * stride.  The twiddle of
   stage s (half size 2^s) for index k is w_b^(k 2^(base - 1 - s)), entry
   2^s + k of the prime's row of WTAB (Montgomery: times 2^32), so that a
   stage's twiddles are contiguous (consecutive threads load consecutive
   words, and short transforms only touch the start of the table). */
__global__ void
k_ntt_sub (uint32_t *res, size_t rowlen, int rows, int P, int mlg, size_t qstep,
           size_t stride, int base, const uint32_t *pr, const uint32_t *pinv,
           const uint32_t *wtab, int inv)
{
  extern __shared__ uint32_t x[];
  const int m = 1 << mlg;
  for (int row = blockIdx.y; row < rows; row += gridDim.y)
  {
  const int i = row % P;
  const uint32_t p = pr[i], p2 = 2 * p, pv = pinv[i];
  const uint32_t *w = wtab + ((size_t) i << base);
  uint32_t *v = res + (size_t) row * rowlen + (size_t) blockIdx.x * qstep;

  for (int e = threadIdx.x; e < m; e += blockDim.x)
    x[e] = v[(size_t) e * stride];
  __syncthreads ();
  if (!inv)
    for (int s = mlg - 1; s >= 0; s--)
      {
        const int h = 1 << s;
        for (int j = threadIdx.x; j < m / 2; j += blockDim.x)
          {
            const int k = j & (h - 1);
            const int i1 = ((j >> s) << (s + 1)) + k, i2 = i1 + h;
            const uint32_t ww = w[h | k];
            const uint32_t a = x[i1], bb = x[i2];
            x[i1] = rns_red (a + bb, p2);
            x[i2] = rns_mont (a - bb + p2, ww, p, pv);
          }
        __syncthreads ();
      }
  else
    for (int s = 0; s < mlg; s++)
      {
        const int h = 1 << s;
        for (int j = threadIdx.x; j < m / 2; j += blockDim.x)
          {
            const int k = j & (h - 1);
            const int i1 = ((j >> s) << (s + 1)) + k, i2 = i1 + h;
            const uint32_t ww = w[h | k];
            const uint32_t a = rns_red (x[i1], p2);
            const uint32_t t = rns_mont (x[i2], ww, p, pv);
            x[i1] = rns_red (a + t, p2);
            x[i2] = rns_red (a - t + p2, p2);
          }
        __syncthreads ();
      }
  for (int e = threadIdx.x; e < m; e += blockDim.x)
    v[(size_t) e * stride] = x[e];
  __syncthreads ();
  }
}

/* twisted transforms: what k_mul_tw and tw_load need (see there) */
struct tw_args {
  const uint2 *tlo, *thi;
  const uint4 *rr;
  const uint32_t *twc;              /* d_tw */
  int K, base, split, r1lg;
};

/* Work folded into a transform pass: the four-step twiddle (TLO != NULL;
   forward after the column transforms, inverse before them) and the final
   scaling of an inverse transform (SC != NULL; at the store). */
struct ntt_fuse {
  const uint2 *tlo, *thi;
  int lg, r1lg;
  const uint2 *sc;
  int nmul;
  int K, KS;                        /* the roots' K; SC's rows of KS + 1 */
  int tw;                           /* twisted (lg = K + TW): the four-step
                                       twiddle's n2 rounded down to a
                                       multiple of 2^TW */
  /* the first pass of a forward transform: entries NZ .. of each row are
     taken as 0 (not read), but entry ONE_AT as 1, if ZON */
  int zon;
  size_t nz, one_at;
  /* the first pass of an inverse: entry e of a row read from SRC (if not
     NULL, else the row itself), times entry e of row (b / MSHARE) P + i of
     MULB (Montgomery, if MULB != NULL; rows as long as the transform's) */
  const uint32_t *src, *mulb;
  int mshare, P;
  const uint4 *rr;                  /* k_ntt_cols, C > ntc: R->d_rr */
  /* k_ntt_rad<TW != 0> (twisted rows): TLG = T, WZ the ordinary table (for
     the 8th roots of unity), TWA for the products in an inverse's first
     pass */
  int tlg;
  const uint32_t *wz;
  tw_args twa;
};

/* the input of a first pass: entry IDX of row ROW (at V), see ntt_fuse */
static __device__ __forceinline__ uint32_t
ntt_in (const uint32_t *v, size_t idx, size_t off, int row, int i,
        size_t rowlen, uint32_t p, uint32_t pv, const ntt_fuse &f)
{
  if (f.zon && idx >= f.nz)
    return idx == f.one_at;
  if (f.src == NULL && f.mulb == NULL)
    return v[off];
  const size_t o = (size_t) row * rowlen + off;
  const uint32_t x = f.src != NULL ? f.src[o] : v[off];
  if (f.mulb == NULL)
    return x;
  return rns_mont (x, f.mulb[((size_t) (row / f.P / f.mshare) * f.P + i)
                             * rowlen + off], p, pv);
}

/* entry (t1, n2) of a four-step row (t1 the column transform's index) times
   w^(+-bitrev (t1) n2) */
static __device__ __forceinline__ uint32_t
ntt_tw (uint32_t v, uint32_t t1, uint32_t n2, const ntt_fuse &f, int base,
        int i, uint32_t p)
{
  const uint32_t k1 = __brev (t1) >> (32 - f.r1lg);
  const uint64_t ex = ((uint64_t) k1 * (n2 >> f.tw)) << (f.K - f.lg + f.tw);
  const uint2 a = f.tlo[((size_t) i << base) + (ex & ((1u << base) - 1))];
  const uint2 b = f.thi[((size_t) i << (f.K - base)) + (ex >> base)];
  const uint32_t y = rns_shoup (v, a.x, a.y, p);
  return rns_shoup (y, b.x, b.y, p);
}

static __device__ __forceinline__ uint32_t
ntt_scale (uint32_t v, const ntt_fuse &f, int i, uint32_t p)
{
  const uint2 c = f.sc[((size_t) i * (f.KS + 1) + f.lg) * 2 + (f.nmul ? 1 : 0)];
  return rns_red (rns_shoup (v, c.x, c.y, p), p);
}

/* The same transforms when they are short (2 <= m <= 32, and the columns
   of four-step transforms k_ntt_cols does not do): one thread per
   butterfly and SPB segments per block (one block per segment would leave
   most threads idle).  Segment g is (row g / NSUB, sub g % NSUB).
   Contiguous segments (STRIDE 1): a segment's threads are consecutive, so
   they load consecutive words.  Strided ones (the columns of the four-step
   transform, consecutive subs adjacent in memory): consecutive threads
   take consecutive segments instead, element e of segment ls at
   x[e SPB + ls]. */
__global__ void
k_ntt_small (uint32_t *res, size_t rowlen, int rows, int P, int mlg,
             size_t nsub, size_t qstep, size_t stride, int base,
             const uint32_t *pr, const uint32_t *pinv, const uint32_t *wtab,
             int inv, ntt_fuse f)
{
  extern __shared__ uint32_t xs[];
  const int m = 1 << mlg, half = m >> 1;
  const int spb = blockDim.x / half;
  const bool col = stride != 1;
  const int ls = col ? threadIdx.x % spb : threadIdx.x / half;
  const int j = col ? threadIdx.x / spb : threadIdx.x % half;
  const int es = col ? spb : 1;               /* x[e es + eo] */
  const int eo = col ? ls : ls * m;
  const size_t nseg = nsub * (size_t) rows;
  for (size_t g0 = (size_t) blockIdx.x * spb; g0 < nseg;
       g0 += (size_t) gridDim.x * spb)
    {
      const size_t g = g0 + ls;
      const bool ok = g < nseg;
      const size_t row = ok ? g / nsub : 0, sub = ok ? g % nsub : 0;
      const int i = (int) (row % P);
      const uint32_t p = pr[i], p2 = 2 * p, pv = pinv[i];
      const uint32_t *w = wtab + ((size_t) i << base);
      uint32_t *v = res + row * rowlen + sub * qstep;
      if (ok)
        {
          const size_t o0 = sub * qstep + (size_t) j * stride;
          const size_t o1 = sub * qstep + (size_t) (j + half) * stride;
          uint32_t y0 = ntt_in (v - sub * qstep, o0, o0, (int) row, i, rowlen,
                                p, pv, f);
          uint32_t y1 = ntt_in (v - sub * qstep, o1, o1, (int) row, i, rowlen,
                                p, pv, f);
          if (f.tlo != NULL && inv)
            {
              y0 = ntt_tw (y0, j, (uint32_t) sub, f, base, i, p);
              y1 = ntt_tw (y1, j + half, (uint32_t) sub, f, base, i, p);
            }
          xs[j * es + eo] = y0;
          xs[(j + half) * es + eo] = y1;
        }
      __syncthreads ();
      if (!inv)
        for (int s = mlg - 1; s >= 0; s--)
          {
            const int h = 1 << s, k = j & (h - 1);
            const int i1 = ((j >> s) << (s + 1)) + k, i2 = i1 + h;
            const uint32_t ww = w[h | k];
            const uint32_t a = xs[i1 * es + eo], bb = xs[i2 * es + eo];
            xs[i1 * es + eo] = rns_red (a + bb, p2);
            xs[i2 * es + eo] = rns_mont (a - bb + p2, ww, p, pv);
            __syncthreads ();
          }
      else
        for (int s = 0; s < mlg; s++)
          {
            const int h = 1 << s, k = j & (h - 1);
            const int i1 = ((j >> s) << (s + 1)) + k, i2 = i1 + h;
            const uint32_t ww = w[h | k];
            const uint32_t a = rns_red (xs[i1 * es + eo], p2);
            const uint32_t t = rns_mont (xs[i2 * es + eo], ww, p, pv);
            xs[i1 * es + eo] = rns_red (a + t, p2);
            xs[i2 * es + eo] = rns_red (a - t + p2, p2);
            __syncthreads ();
          }
      if (ok)
        {
          uint32_t y0 = xs[j * es + eo], y1 = xs[(j + half) * es + eo];
          if (f.tlo != NULL && !inv)
            {
              y0 = ntt_tw (y0, j, (uint32_t) sub, f, base, i, p);
              y1 = ntt_tw (y1, j + half, (uint32_t) sub, f, base, i, p);
            }
          if (f.sc != NULL)
            {
              y0 = ntt_scale (y0, f, i, p);
              y1 = ntt_scale (y1, f, i, p);
            }
          v[(size_t) j * stride] = y0;
          v[(size_t) (j + half) * stride] = y1;
        }
      __syncthreads ();
    }
}

/* The same transforms for 2^6 <= m <= 2^base, one segment per block (short
   ones several), R stages per pass (R = 3, the last pass of a transform
   fewer): each thread takes 2^R elements into registers, does the R
   radix-2 stages on them exactly as k_ntt_sub would (same butterflies,
   twiddles and lazy reductions), and writes them back, so a pass is one
   round trip through shared memory and one barrier.  Shared memory is not
   padded but swizzled (word e at e xor bits 5..9 of e: bank conflicts as
   with one word of padding per 32, and three rows of 2^13 fit an SM).
   Forward (decimation in frequency), stages s, s-1, ..., s-R+1: the
   elements b + t 2^(s-R+1), t < 2^R, for b with bits s-R+1 .. s clear.
   Inverse (in time), stages s .. s+R-1: the elements b + t 2^s.  The 2^r
   twiddles of a group at stage lo + r are W^bl times the 2^(r+1)-th roots
   of unity (W^bl from the table, the roots ZC: stage 2's twiddles), one
   load instead of 2^r. */
#define NTT_PADI(e) ((e) ^ (((e) >> 5) & 31))

template<int R, bool TAB = false>
__device__ __forceinline__ void
ntt_rad_pass (uint32_t *x, int m, int s, uint32_t p, uint32_t pv,
              const uint32_t * __restrict__ w, const uint32_t (&zc)[4],
              int inv)
{
  /* TAB (twisted, rounded table W, for the passes whose lowest stage is
     below the twist T): every twiddle from the table (the rounded indices
     there are not W^bl times roots of unity) */
  const int T = 1 << R, groups = m >> R;
  for (int gi = threadIdx.x; gi < groups; gi += blockDim.x)
    {
      /* b: the group's base index, its R bits at the pass's stages clear */
      const int lo = inv ? s : s - R + 1;
      const int b = ((gi >> lo) << (lo + R)) | (gi & ((1 << lo) - 1));
      const int st = 1 << lo, bl = b & (st - 1);
      uint32_t v[T];
#pragma unroll
      for (int t = 0; t < T; t++)
        v[t] = x[NTT_PADI (b + t * st)];
      const uint32_t p2 = 2 * p;
      /* at stage lo + r the twiddle index is (b + t st) mod 2^(lo + r)
         = bl + (t mod 2^r) st: 2^r distinct ones */
      if (!inv)
#pragma unroll
        for (int r = R - 1; r >= 0; r--)
          {
            const int sp = lo + r, h = 1 << r;
            uint32_t ww[1 << (R - 1)];
            ww[0] = __ldg (&w[(1 << sp) | bl]);
#pragma unroll
            for (int u = 1; u < h; u++)
              ww[u] = TAB ? __ldg (&w[(1 << sp) | (bl + (u << lo))])
                      : rns_red (rns_mont (ww[0], zc[u << (2 - r)], p, pv), p);
#pragma unroll
            for (int t = 0; t < T; t++)
              if (!(t & h))
                {
                  const uint32_t wt = ww[t & (h - 1)];
                  const uint32_t a = v[t], bb = v[t + h];
                  v[t] = rns_red (a + bb, p2);
                  v[t + h] = rns_mont (a - bb + p2, wt, p, pv);
                }
          }
      else
#pragma unroll
        for (int r = 0; r < R; r++)
          {
            const int sp = lo + r, h = 1 << r;
            uint32_t ww[1 << (R - 1)];
            ww[0] = __ldg (&w[(1 << sp) | bl]);
#pragma unroll
            for (int u = 1; u < h; u++)
              ww[u] = TAB ? __ldg (&w[(1 << sp) | (bl + (u << lo))])
                      : rns_red (rns_mont (ww[0], zc[u << (2 - r)], p, pv), p);
#pragma unroll
            for (int t = 0; t < T; t++)
              if (!(t & h))
                {
                  const uint32_t wt = ww[t & (h - 1)];
                  const uint32_t a = rns_red (v[t], p2);
                  const uint32_t tt = rns_mont (v[t + h], wt, p, pv);
                  v[t] = rns_red (a + tt, p2);
                  v[t + h] = rns_red (a - tt + p2, p2);
                }
          }
#pragma unroll
      for (int t = 0; t < T; t++)
        x[NTT_PADI (b + t * st)] = v[t];
    }
}

/* The pointwise product of twisted transforms (lg = K + T, r = 2^T; see
   the top): block q of r entries of a row (entry t1 2^split + n2 for the
   four-step rows of 2^split, ntt_split; q = n2 >> T) holds H a(f), H the
   Walsh-Hadamard matrix ((-1)^popcount (i & j)) and a(f) = (A_0 (w^f), ..,
   A_(r-1) (w^f)), f = bitrev (t1) + R1 bitrev (q), w of order 2^K (tlo,
   thi).  The product is H z 2^(-2T) 2^-32 (as rns_mont would), z = (H u)
   (H v) in F_p[x] / (x^r - w^f), so that the inverse (which applies H
   again, then the scale of length 2^lg) gives the cyclic product.
   Products summed in 64 bits (U, V < p: 8 of them and m p fit, the
   Montgomery result is below 3p) and reduced every 8. */

/* w^f of block q of four-step row t1, times 2^32 */
static __device__ __forceinline__ uint32_t
tw_c (const tw_args &g, int T, uint32_t t1, uint32_t q, int i, uint32_t p)
{
  const uint32_t k1 = g.r1lg > 0 ? __brev (t1) >> (32 - g.r1lg) : 0;
  const uint32_t k2 = __brev (q) >> (32 - (g.split - T));
  const uint32_t f = k1 + (k2 << g.r1lg);
  const uint2 lo = g.tlo[((size_t) i << g.base) + (f & ((1u << g.base) - 1))];
  const uint2 hi = g.thi[((size_t) i << (g.K - g.base)) + (f >> g.base)];
  const uint32_t c0 = rns_red (rns_shoup (lo.x, hi.x, hi.y, p), p);
  const uint4 m32 = g.rr[i];
  return rns_red (rns_shoup (c0, m32.x, m32.y, p), p);
}

/* U, V (entries in [0, 4p)) <- the product, in [0, 2p), CM = w^f 2^32,
   SC = 2^(32 - 2T) */
template<int T>
static __device__ __forceinline__ void
tw_mul (uint32_t (&U)[1 << T], uint32_t (&V)[1 << T], uint32_t cm,
        uint32_t sc, uint32_t p, uint32_t pv)
{
  const int RR = 1 << T;
  const uint32_t p2 = 2 * p;
#pragma unroll
  for (int j = 0; j < RR; j++)
    {
      U[j] = rns_red (U[j], p2);
      V[j] = rns_red (V[j], p2);
    }
  /* H, lazily in [0, 2p), then canonical */
#pragma unroll
  for (int h = 1; h < RR; h <<= 1)
#pragma unroll
    for (int j = 0; j < RR; j++)
      if (!(j & h))
        {
          const uint32_t u0 = U[j], u1 = U[j + h];
          U[j] = rns_red (u0 + u1, p2);
          U[j + h] = rns_red (u0 - u1 + p2, p2);
          const uint32_t v0 = V[j], v1 = V[j + h];
          V[j] = rns_red (v0 + v1, p2);
          V[j + h] = rns_red (v0 - v1 + p2, p2);
        }
#pragma unroll
  for (int j = 0; j < RR; j++)
    {
      U[j] = rns_red (U[j], p);
      V[j] = rns_red (V[j], p);
    }
  uint32_t Z[RR];
#pragma unroll
  for (int k = 0; k < RR; k++)
    {
      /* sum_(j <= k) U_j V_(k-j) and sum_(j > k) U_j V_(k+r-j) */
      uint32_t s0 = 0, s1 = 0;
      uint64_t acc = 0;
#pragma unroll
      for (int j = 0; j <= k; j++)
        {
          acc += (uint64_t) U[j] * V[k - j];
          if ((j & 7) == 7 || j == k)
            {
              const uint32_t m = (uint32_t) acc * pv;
              const uint32_t y = (uint32_t) ((acc + (uint64_t) m * p) >> 32);
              s0 = rns_red (s0 + rns_red (y, p2), p2);
              acc = 0;
            }
        }
      if (k < RR - 1)
        {
#pragma unroll
          for (int j = k + 1; j < RR; j++)
            {
              acc += (uint64_t) U[j] * V[k + RR - j];
              if (((j - k - 1) & 7) == 7 || j == RR - 1)
                {
                  const uint32_t m = (uint32_t) acc * pv;
                  const uint32_t y
                    = (uint32_t) ((acc + (uint64_t) m * p) >> 32);
                  s1 = rns_red (s1 + rns_red (y, p2), p2);
                  acc = 0;
                }
            }
          s1 = rns_mont (s1, cm, p, pv);
        }
      Z[k] = rns_red (s0 + s1, p2);
    }
#pragma unroll
  for (int h = 1; h < RR; h <<= 1)
#pragma unroll
    for (int j = 0; j < RR; j++)
      if (!(j & h))
        {
          const uint32_t z0 = Z[j], z1 = Z[j + h];
          Z[j] = rns_red (z0 + z1, p2);
          Z[j + h] = rns_red (z0 - z1 + p2, p2);
        }
#pragma unroll
  for (int j = 0; j < RR; j++)
    U[j] = rns_mont (Z[j], sc, p, pv);
}

/* the separate pointwise product (rns_mul): one thread per block */
template<int T>
__global__ void __launch_bounds__ (256)
k_mul_tw (uint32_t *r, const uint32_t *a, const uint32_t *b, size_t rowlen,
          int rows, int P, int lg, int share, const uint32_t *pr,
          const uint32_t *pinv, tw_args g)
{
  const int RR = 1 << T;
  const size_t nblk = (size_t) rows << (lg - T);
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x; x < nblk;
       x += (size_t) gridDim.x * blockDim.x)
    {
      const size_t row = x >> (lg - T);
      const size_t e0 = (x & (((size_t) 1 << (lg - T)) - 1)) << T;
      const int i = (int) (row % P);
      const uint32_t p = pr[i], pv = pinv[i];
      const size_t off = row * rowlen + e0;
      const size_t boff = (row / P / share * P + i) * rowlen + e0;
      uint32_t U[RR], V[RR];
#pragma unroll
      for (int j = 0; j < RR; j++)
        {
          U[j] = a[off + j];
          V[j] = b[boff + j];
        }
      const uint32_t cm
        = tw_c (g, T, (uint32_t) (e0 >> g.split),
                (uint32_t) ((e0 & (((size_t) 1 << g.split) - 1)) >> T), i, p);
      tw_mul<T> (U, V, cm, g.twc[(size_t) i * (RNS_TWMAX + 1) + T], p, pv);
#pragma unroll
      for (int j = 0; j < RR; j++)
        r[off + j] = U[j];
    }
}

/* the first pass of a twisted inverse (k_ntt_rad<true>'s rows of M = 2^mlg
   entries, four-step row T1, MULB set): the block products into X */
template<int T>
static __device__ __forceinline__ void
tw_load (uint32_t *x, int m, const uint32_t *v, size_t q0, int row, int i,
         size_t rowlen, uint32_t p, uint32_t pv, const ntt_fuse &f,
         const tw_args &g, uint32_t t1)
{
  const int RR = 1 << T;
  const uint32_t sc = g.twc[(size_t) i * (RNS_TWMAX + 1) + T];
  for (int q = threadIdx.x; q < (m >> T); q += blockDim.x)
    {
      uint32_t U[RR], V[RR];
      const size_t o = (size_t) row * rowlen + q0 + ((size_t) q << T);
      const uint32_t *mb = f.mulb + ((size_t) (row / f.P / f.mshare) * f.P + i)
                           * rowlen + q0 + ((size_t) q << T);
#pragma unroll
      for (int j = 0; j < RR; j++)
        {
          U[j] = f.src != NULL ? f.src[o + j] : v[((size_t) q << T) + j];
          V[j] = mb[j];
        }
      tw_mul<T> (U, V, tw_c (g, T, t1, (uint32_t) q, i, p), sc, p, pv);
#pragma unroll
      for (int j = 0; j < RR; j++)
        x[NTT_PADI ((q << T) + j)] = U[j];
    }
}

/* TW 0: the ordinary transforms; else twisted rows (TAB, the rounded
   table): TW < 0 alone, TW = T > 0 with the products of an inverse's first
   pass (f.mulb, tw_load<T>) */
template<int TW>
__global__ void
k_ntt_rad (uint32_t *res, size_t rowlen, int rows, int P, int mlg,
           size_t qstep, size_t stride, int base, const uint32_t *pr,
           const uint32_t *pinv, const uint32_t *wtab, int inv, ntt_fuse f)
{
  /* blockDim.y rows (segments) per block, each with blockDim.x threads and
     its own part of the shared memory */
  extern __shared__ uint32_t xsh[];
  constexpr bool TAB = TW != 0;
  const int m = 1 << mlg;
  uint32_t *x = xsh + threadIdx.y * m;
  for (int r0 = blockIdx.y * blockDim.y; r0 < rows;
       r0 += gridDim.y * blockDim.y)
    {
      const int row = r0 + threadIdx.y;
      const bool ok = row < rows;
      const int i = (ok ? row : 0) % P;
      const uint32_t p = pr[i], pv = pinv[i];
      const uint32_t *w = wtab + ((size_t) i << base);
      /* the 8th roots of unity (stage 2's twiddles) */
      const uint32_t *wz = TAB ? f.wz + ((size_t) i << base) : w;
      const uint32_t zc[4] = { 0, wz[5], wz[6], wz[7] };
      uint32_t *v = res + (size_t) (ok ? row : 0) * rowlen
                    + (size_t) blockIdx.x * qstep;
      const size_t q0 = (size_t) blockIdx.x * qstep;
      if (TW > 0 && ok)
        /* twisted inverse: the block products (stride 1, row t1 =
           blockIdx.x of the four-step matrix) */
        tw_load<(TW > 0 ? TW : 1)> (x, m, v, q0, row, i, rowlen, p, pv, f,
                                    f.twa, blockIdx.x);
      else if (ok && !f.zon && f.src == NULL && f.mulb == NULL)
        for (int e = threadIdx.x; e < m; e += blockDim.x)
          x[NTT_PADI (e)] = v[(size_t) e * stride];
      else if (ok)
        for (int e = threadIdx.x; e < m; e += blockDim.x)
          {
            const size_t o = q0 + (size_t) e * stride;
            x[NTT_PADI (e)] = ntt_in (v - q0, o, o, row, i, rowlen, p, pv, f);
          }
      __syncthreads ();
      /* twisted: the passes with a stage below T from the table alone */
      if (!inv)
        for (int s = mlg - 1; s >= 0; s -= 3)
          {
            const int r = s + 1 < 3 ? s + 1 : 3;
            if (TAB && s - r + 1 < f.tlg)
              {
                if (r == 3)
                  ntt_rad_pass<3, true> (x, m, s, p, pv, w, zc, 0);
                else if (r == 2)
                  ntt_rad_pass<2, true> (x, m, s, p, pv, w, zc, 0);
                else
                  ntt_rad_pass<1, true> (x, m, s, p, pv, w, zc, 0);
              }
            else if (r == 3)
              ntt_rad_pass<3> (x, m, s, p, pv, w, zc, 0);
            else if (r == 2)
              ntt_rad_pass<2> (x, m, s, p, pv, w, zc, 0);
            else
              ntt_rad_pass<1> (x, m, s, p, pv, w, zc, 0);
            __syncthreads ();
          }
      else
        for (int s = 0; s < mlg; s += 3)
          {
            const int r = mlg - s < 3 ? mlg - s : 3;
            if (TAB && s < f.tlg)
              {
                if (r == 3)
                  ntt_rad_pass<3, true> (x, m, s, p, pv, w, zc, 1);
                else if (r == 2)
                  ntt_rad_pass<2, true> (x, m, s, p, pv, w, zc, 1);
                else
                  ntt_rad_pass<1, true> (x, m, s, p, pv, w, zc, 1);
              }
            else if (r == 3)
              ntt_rad_pass<3> (x, m, s, p, pv, w, zc, 1);
            else if (r == 2)
              ntt_rad_pass<2> (x, m, s, p, pv, w, zc, 1);
            else
              ntt_rad_pass<1> (x, m, s, p, pv, w, zc, 1);
            __syncthreads ();
          }
      if (ok)
        {
          if (f.sc != NULL)
            for (int e = threadIdx.x; e < m; e += blockDim.x)
              v[(size_t) e * stride] = ntt_scale (x[NTT_PADI (e)], f, i, p);
          else
            for (int e = threadIdx.x; e < m; e += blockDim.x)
              v[(size_t) e * stride] = x[NTT_PADI (e)];
        }
      __syncthreads ();
    }
}

/* Fused in-block convolutions (2^6 <= m <= 2^13): the transforms of
   k_ntt_rad, the pointwise product and the inverse in one kernel, one row
   (polynomial b, prime i) per thread group as in k_ntt_rad, the operands
   read once and the result written once.  Each thread keeps the entries e
   = tx + th j of its row's first operand in registers (m / th <= 16)
   while the second is transformed in the same shared memory.
   MODE CF_PREP: the forward transform of X only (into OUT).
   MODE CF_TWO: forward X and Y, product, inverse; with MONIC, X and Y
   have a 1 at entry NX (resp. NY); KX / KY != NULL: their transforms are
   also stored there.
   MODE CF_PRE: forward X, product with the transform YP (row (b / SHARE)
   P + i), inverse.
   MODE CF_CORR: the product of BP and the kept transform of a child at -f
   (as k_mul_corr), inverse.
   Inputs: X rows of XRL words with NX entries (the rest of the transform
   input is zero), Y the same.  OUT rows of m words, may be X or Y (each
   row's inputs are read before its output is written). */
enum { CF_PREP, CF_TWO, CF_PRE, CF_CORR };

struct cf_args {
  uint32_t *out;
  const uint32_t *x, *y;
  size_t xrl, yrl;
  int nx, ny, monic, share;
  uint32_t *kx, *ky;
  const uint32_t *map;            /* CF_CORR: negmap */
  const uint2 *sc;
  int K;
  /* rows of SEGS segments of m (the rows pass of a four-step transform of
     length SEGS m, whose column pass is done apart: NOSCALE), OUT, KX, KY
     (and CF_CORR's X, Y, BP) rows of ORL words */
  int segs, noscale;
  size_t orl;
};


/* k_ntt_rad's passes, not inlined (k_conv_fused keeps other values live
   across them) */
static __device__ __noinline__ void
cf_fwd (uint32_t *x, int m, int mlg, uint32_t p, uint32_t pv,
        const uint32_t *w, const uint32_t (&zc)[4])
{
  for (int s = mlg - 1; s >= 0; s -= 3)
    {
      const int r = s + 1 < 3 ? s + 1 : 3;
      if (r == 3)
        ntt_rad_pass<3> (x, m, s, p, pv, w, zc, 0);
      else if (r == 2)
        ntt_rad_pass<2> (x, m, s, p, pv, w, zc, 0);
      else
        ntt_rad_pass<1> (x, m, s, p, pv, w, zc, 0);
      __syncthreads ();
    }
}

static __device__ __noinline__ void
cf_inv (uint32_t *x, int m, int mlg, uint32_t p, uint32_t pv,
        const uint32_t *w, const uint32_t (&zc)[4])
{
  for (int s = 0; s < mlg; s += 3)
    {
      const int r = mlg - s < 3 ? mlg - s : 3;
      if (r == 3)
        ntt_rad_pass<3> (x, m, s, p, pv, w, zc, 1);
      else if (r == 2)
        ntt_rad_pass<2> (x, m, s, p, pv, w, zc, 1);
      else
        ntt_rad_pass<1> (x, m, s, p, pv, w, zc, 1);
      __syncthreads ();
    }
}

template<int MODE, int NV>
__global__ void __launch_bounds__ (NV == 16 ? 512 : 1024, NV == 16 ? 2 : 1)
k_conv_fused (int rows, int P, int mlg, int base, const uint32_t *pr,
              const uint32_t *pinv, const uint32_t *wf, const uint32_t *wi,
              cf_args g)
{
  extern __shared__ uint32_t xsh[];
  const int m = 1 << mlg, th = blockDim.x, nv = m / th;
  uint32_t *x = xsh + threadIdx.y * m;
  for (int r0 = blockIdx.y * blockDim.y; r0 < rows;
       r0 += gridDim.y * blockDim.y)
    {
      const int vrow = r0 + threadIdx.y;
      const bool ok = vrow < rows;
      const int rw = (ok ? vrow : 0) / g.segs;
      const size_t so = (size_t) ((ok ? vrow : 0) % g.segs) * m;
      const int i = rw % P;
      const uint32_t p = pr[i], pv = pinv[i], p2 = 2 * p;
      const uint32_t *w = wf + ((size_t) i << base);
      const uint32_t *wv = wi + ((size_t) i << base);
      const uint32_t zcf[4] = { 0, w[5], w[6], w[7] };
      const uint32_t zci[4] = { 0, wv[5], wv[6], wv[7] };
      uint32_t xr[NV];
      if (MODE != CF_CORR)
        {
          const uint32_t *xs = g.x + (size_t) rw * g.xrl + so;
          if (ok)
#pragma unroll
            for (int j = 0; j < NV; j++)
              if (j < nv)
                {
                  const int e = threadIdx.x + th * j;
                  x[NTT_PADI (e)] = e < g.nx ? xs[e]
                                    : (g.monic && e == g.nx);
                }
          __syncthreads ();
          cf_fwd (x, m, mlg, p, pv, w, zcf);
          uint32_t *kx = MODE == CF_PREP ? g.out : g.kx;   /* rows of ORL */
#pragma unroll
          for (int j = 0; j < NV; j++)
            if (j < nv)
              {
                const int e = threadIdx.x + th * j;
                xr[j] = x[NTT_PADI (e)];
                if (ok && kx != NULL)
                  kx[(size_t) rw * g.orl + so + e] = xr[j];
              }
        }
      if (MODE == CF_PREP)
        {
          __syncthreads ();
          continue;
        }
      if (MODE == CF_TWO)
        {
          const uint32_t *ys = g.y + (size_t) rw * g.yrl + so;
          __syncthreads ();
          if (ok)
#pragma unroll
            for (int j = 0; j < NV; j++)
              if (j < nv)
                {
                  const int e = threadIdx.x + th * j;
                  x[NTT_PADI (e)] = e < g.ny ? ys[e]
                                    : (g.monic && e == g.ny);
                }
          __syncthreads ();
          cf_fwd (x, m, mlg, p, pv, w, zcf);
#pragma unroll
          for (int j = 0; j < NV; j++)
            if (j < nv)
              {
                const int e = threadIdx.x + th * j;
                const uint32_t yv = x[NTT_PADI (e)];
                if (ok && g.ky != NULL)
                  g.ky[(size_t) rw * g.orl + so + e] = yv;
                x[NTT_PADI (e)] = rns_mont (xr[j], yv, p, pv);
              }
        }
      else if (MODE == CF_PRE)
        {
          const uint32_t *ys
            = g.y + ((size_t) (rw / P / g.share) * P + i) * g.yrl + so;
#pragma unroll
          for (int j = 0; j < NV; j++)
            if (j < nv)
              {
                const int e = threadIdx.x + th * j;
                x[NTT_PADI (e)] = rns_mont (xr[j], ok ? ys[e] : 0, p, pv);
              }
        }
      else if (MODE == CF_CORR)
        {
          /* item rw / P: node item / 2, its right child (even) or left */
          const size_t item = rw / P, src = (item >> 1) * P + i;
          const uint32_t *k = ((item & 1) ? g.x : g.y) + src * g.orl;
          const uint32_t *bp = g.kx + src * g.orl + so;   /* B's transforms */
          if (ok)
#pragma unroll
            for (int j = 0; j < NV; j++)
              if (j < nv)
                {
                  const int e = threadIdx.x + th * j;
                  const uint32_t mp = g.map[so + e];
                  uint32_t c = k[mp & 0x7fffffffu] + p2
                               - ((mp >> 31) ? p - 1 : 1);
                  c = rns_red (c, p2);
                  x[NTT_PADI (e)] = rns_mont (bp[e], c, p, pv);
                }
        }
      __syncthreads ();
      cf_inv (x, m, mlg, p, pv, wv, zci);
      if (ok)
        {
          const uint2 c = g.sc[((size_t) i * (g.K + 1) + mlg) * 2 + 1];
          uint32_t *o = g.out + (size_t) rw * g.orl + so;
#pragma unroll
          for (int j = 0; j < NV; j++)
            if (j < nv)
              {
                const int e = threadIdx.x + th * j;
                const uint32_t v = x[NTT_PADI (e)];
                o[e] = g.noscale ? v
                       : rns_red (rns_shoup (v, c.x, c.y, p), p);
              }
        }
      __syncthreads ();
    }
}

/* The column pass of a four-step transform of length 2^lg = R1 R2, R1 =
   2^C <= 8 (C = lg - SL), R2 = 2^SL, in registers: one thread per
   column n2 of a row, its R1 entries t1 R2 + n2 (consecutive threads,
   consecutive columns: the loads are coalesced), with the twiddle
   w_lg^(+-bitrev (t1) n2) of the four-step transform (forward after the
   column transform, inverse before it, as in k_ntt_small).  The twiddles
   a^k, a = w_lg^(+-n2) from TC, come from products in registers (canonical,
   so that they can multiply lazy values); those of the length R1
   transform are WTAB's (as in k_ntt_sub).  SC != NULL (inverse): the final
   scaling at the store. */
static __host__ __device__ constexpr int
ntt_brev (int t, int c)
{
  return c == 0 ? 0 : ((t & 1) << (c - 1)) | ntt_brev (t >> 1, c - 1);
}

template<int C>
__global__ void __launch_bounds__ (256)
k_ntt_cols (uint32_t *res, size_t rowlen, int rows, int P, int base, int sl,
            const uint32_t *pr, const uint32_t *pinv, const uint32_t *wtab,
            const uint32_t *tc, int ncol, int inv, ntt_fuse f)
{
  const int T = 1 << C;
  const size_t R2 = (size_t) 1 << sl, total = (size_t) rows << sl;
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x; x < total;
       x += (size_t) gridDim.x * blockDim.x)
    {
      const uint32_t row = (uint32_t) (x >> sl);
      const size_t n2 = x & (R2 - 1);
      const int i = (int) (row % (uint32_t) P);
      const uint32_t p = pr[i], p2 = 2 * p, pv = pinv[i];
      const uint32_t *w = wtab + ((size_t) i << base);
      uint32_t *v = res + row * rowlen + n2;
      uint32_t y[T], tw[T];
      if (!f.zon)
#pragma unroll
        for (int t = 0; t < T; t++)
          y[t] = v[(size_t) t << sl];
      else
#pragma unroll
        for (int t = 0; t < T; t++)
          {
            const size_t o = ((size_t) t << sl) + n2;
            y[t] = o >= f.nz ? o == f.one_at : v[(size_t) t << sl];
          }
      /* tw[k] = a^k, k >= 1 */
      if (C <= ncol && f.tw == 0)
        tw[1] = __ldg (&tc[(((size_t) i * ncol + C - 1) << sl) + n2]);
      else
        {
          /* w_(sl+C)^(+-n2) = w^(+-n2 2^(K-sl-C)) from the four-step
             twiddles (plain, Shoup pairs), times 2^32 (f.rr); twisted,
             n2 rounded down to a multiple of 2^tw */
          const size_t ex = (n2 >> f.tw) << (f.K - sl - C + f.tw);
          const uint2 lo = f.tlo[((size_t) i << base) + (ex & ((1u << base) - 1))];
          const uint2 hi = f.thi[((size_t) i << (f.K - base)) + (ex >> base)];
          const uint32_t y = rns_red (rns_shoup (lo.x, hi.x, hi.y, p), p);
          const uint4 r = f.rr[i];
          tw[1] = rns_red (rns_shoup (y, r.x, r.y, p), p);
        }
#pragma unroll
      for (int k = 2; k < T; k++)
        tw[k] = rns_red (rns_mont (tw[k - 1], tw[1], p, pv), p);
      if (inv)
#pragma unroll
        for (int t = 1; t < T; t++)
          y[t] = rns_mont (y[t], tw[ntt_brev (t, C)], p, pv);
      if (!inv)
#pragma unroll
        for (int r = C - 1; r >= 0; r--)
          {
            const int h = 1 << r;
#pragma unroll
            for (int t = 0; t < T; t++)
              if (!(t & h))
                {
                  const uint32_t a = y[t], bb = y[t + h];
                  y[t] = rns_red (a + bb, p2);
                  y[t + h] = rns_mont (a - bb + p2, __ldg (&w[h | (t & (h - 1))]),
                                       p, pv);
                }
          }
      else
#pragma unroll
        for (int r = 0; r < C; r++)
          {
            const int h = 1 << r;
#pragma unroll
            for (int t = 0; t < T; t++)
              if (!(t & h))
                {
                  const uint32_t a = rns_red (y[t], p2);
                  const uint32_t tt = rns_mont (y[t + h],
                                                __ldg (&w[h | (t & (h - 1))]),
                                                p, pv);
                  y[t] = rns_red (a + tt, p2);
                  y[t + h] = rns_red (a - tt + p2, p2);
                }
          }
      if (!inv)
#pragma unroll
        for (int t = 1; t < T; t++)
          y[t] = rns_mont (y[t], tw[ntt_brev (t, C)], p, pv);
      if (f.sc != NULL)
#pragma unroll
        for (int t = 0; t < T; t++)
          y[t] = ntt_scale (y[t], f, i, p);
#pragma unroll
      for (int t = 0; t < T; t++)
        v[(size_t) t << sl] = y[t];
    }
}

/* w^EX (w of order 2^K, f's tables: forward or inverse) times 2^32 */
static __device__ __forceinline__ uint32_t
ntt_wpow (const ntt_fuse &f, int base, int i, uint32_t p, uint64_t ex)
{
  const uint2 lo = f.tlo[((size_t) i << base) + (ex & ((1u << base) - 1))];
  const uint2 hi = f.thi[((size_t) i << (f.K - base)) + (ex >> base)];
  const uint32_t y = rns_red (rns_shoup (lo.x, hi.x, hi.y, p), p);
  const uint4 r = f.rr[i];
  return rns_red (rns_shoup (y, r.x, r.y, p), p);
}

/* Long columns (2^C, C = C1 + C2 = lg - SL > 7, C1, C2 <= 5) of a
   four-step transform: the column transform as a four-step itself, two
   passes like k_ntt_cols (one thread per column and other index, the
   entries in registers): with column index t = t2 + 2^C2 t1 (entry t 2^SL
   + n2), pass A (PASS 0) the transforms of length 2^C1 over t1, then the
   twiddle w_(2^C)^(k1 t2), k1 = bitrev (t1); pass B (PASS 1) those of
   length 2^C2 over t2, then the four-step twiddle w_lg^(k n2), k =
   bitrev_C (t) (n2 rounded down to a multiple of 2^f.tw when twisted).
   The column's frequencies then sit in bit-reversed order as with one
   pass (ntt_split, negmap, k_mul_tw).  Inverse: pass B (twiddle, then
   transform), then pass A (twiddle, transform, the scaling).  Twiddles
   from f.tlo, f.thi (forward or inverse), w^(e + j d) by products in
   registers. */
template<int C, int PASS>
__global__ void __launch_bounds__ (256)
k_ntt_c6 (uint32_t *res, size_t rowlen, int rows, int P, int base, int sl,
          int c1, int c2, const uint32_t *pr, const uint32_t *pinv,
          const uint32_t *wtab, int inv, ntt_fuse f)
{
  const int T = 1 << C;
  const int olg = PASS == 0 ? c2 : c1;
  const size_t R2 = (size_t) 1 << sl;
  const size_t total = (size_t) rows << (sl + olg);
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x; x < total;
       x += (size_t) gridDim.x * blockDim.x)
    {
      const uint32_t row = (uint32_t) (x >> (sl + olg));
      const size_t n2 = x & (R2 - 1);
      const uint32_t o = (uint32_t) ((x >> sl) & ((1u << olg) - 1));
      const int i = (int) (row % (uint32_t) P);
      const uint32_t p = pr[i], p2 = 2 * p, pv = pinv[i];
      const uint32_t *w = wtab + ((size_t) i << base);
      uint32_t *v = res + (size_t) row * rowlen + n2;
      /* entry t of this thread's transform: column index (t2, t1) */
      auto off = [&] (int t) -> size_t
        {
          return (PASS == 0 ? (size_t) o + ((size_t) t << c2)
                            : (size_t) t + ((size_t) o << c2)) << sl;
        };
      uint32_t y[T], tw[T];
      if (!f.zon)
#pragma unroll
        for (int t = 0; t < T; t++)
          y[t] = v[off (t)];
      else
#pragma unroll
        for (int t = 0; t < T; t++)
          {
            const size_t e = off (t) + n2;
            y[t] = e >= f.nz ? e == f.one_at : v[off (t)];
          }
      /* tw[k]: the twiddle of the entry holding frequency k (k1 in pass
         A, k2 in pass B): b0 a^k */
      {
        uint64_t e0, ed;
        if (PASS == 0)
          {
            e0 = 0;
            ed = (uint64_t) o << (f.K - c1 - c2);
          }
        else
          {
            const uint64_t m = n2 >> f.tw;
            const int sh = f.K - f.lg + f.tw;
            const uint32_t k1 = c1 > 0 ? __brev (o) >> (32 - c1) : 0;
            e0 = ((uint64_t) k1 * m) << sh;
            ed = (m << c1) << sh;
          }
        const uint32_t a = ntt_wpow (f, base, i, p, ed);
        tw[0] = ntt_wpow (f, base, i, p, e0);
#pragma unroll
        for (int k = 1; k < T; k++)
          tw[k] = rns_red (rns_mont (tw[k - 1], a, p, pv), p);
      }
      if (inv)
#pragma unroll
        for (int t = 0; t < T; t++)
          if (PASS == 1 || t > 0)
            y[t] = rns_mont (y[t], tw[ntt_brev (t, C)], p, pv);
      if (!inv)
#pragma unroll
        for (int r = C - 1; r >= 0; r--)
          {
            const int h = 1 << r;
#pragma unroll
            for (int t = 0; t < T; t++)
              if (!(t & h))
                {
                  const uint32_t a = y[t], bb = y[t + h];
                  y[t] = rns_red (a + bb, p2);
                  y[t + h] = rns_mont (a - bb + p2, __ldg (&w[h | (t & (h - 1))]),
                                       p, pv);
                }
          }
      else
#pragma unroll
        for (int r = 0; r < C; r++)
          {
            const int h = 1 << r;
#pragma unroll
            for (int t = 0; t < T; t++)
              if (!(t & h))
                {
                  const uint32_t a = rns_red (y[t], p2);
                  const uint32_t tt = rns_mont (y[t + h],
                                                __ldg (&w[h | (t & (h - 1))]),
                                                p, pv);
                  y[t] = rns_red (a + tt, p2);
                  y[t + h] = rns_red (a - tt + p2, p2);
                }
          }
      if (!inv)
#pragma unroll
        for (int t = 0; t < T; t++)
          if (PASS == 1 || t > 0)
            y[t] = rns_mont (y[t], tw[ntt_brev (t, C)], p, pv);
      if (f.sc != NULL)
#pragma unroll
        for (int t = 0; t < T; t++)
          y[t] = ntt_scale (y[t], f, i, p);
#pragma unroll
      for (int t = 0; t < T; t++)
        v[off (t)] = y[t];
    }
}

/* four-step twiddle: entry t1 R2 + n2 of a row of length 2^lg (after the
   column pass t1 holds frequency k1 = bitrev (t1)) times w^(+-k1 n2), w of
   order 2^lg = w_max^(2^(K - lg)) */
__global__ void
k_twiddle (uint32_t *res, size_t rowlen, int rows, int P, int lg, int r1lg,
           int base, int K, const uint32_t *pr, const uint2 *tlo,
           const uint2 *thi, int tw)
{
  /* TW > 0 (twisted, lg = K + TW): n2 rounded down to a multiple of 2^TW,
     w^(k1 n2) = w_K^(k1 (n2 >> TW)) */
  for (int row = blockIdx.y; row < rows; row += gridDim.y)
  {
  const int i = row % P;
  const uint32_t p = pr[i];
  const size_t len = (size_t) 1 << lg;
  uint32_t *v = res + (size_t) row * rowlen;
  const uint2 *lo = tlo + ((size_t) i << base);
  const uint2 *hi = thi + ((size_t) i << (K - base));
  for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < len;
       e += (size_t) gridDim.x * blockDim.x)
    {
      const uint32_t t1 = (uint32_t) (e >> base);
      const uint32_t n2 = (uint32_t) (e & ((1u << base) - 1));
      const uint32_t k1 = __brev (t1) >> (32 - r1lg);
      const uint64_t ex = ((uint64_t) k1 * (n2 >> tw)) << (K - lg + tw);
      const uint2 a = lo[ex & ((1u << base) - 1)];
      const uint2 b = hi[ex >> base];
      uint32_t y = rns_shoup (v[e], a.x, a.y, p);
      v[e] = rns_shoup (y, b.x, b.y, p);
    }
  }
}

/* times 2^-lg (and 2^32 with NMUL), canonical */
/* Flat loops over all ROWS x LEN entries (rows of any length, short ones
   included, keep every thread busy); LEN a power of 2. */
__global__ void
k_scale (uint32_t *res, size_t rowlen, int rows, int P, int lg, int K,
         int nmul, const uint32_t *pr, const uint2 *sc)
{
  const size_t total = (size_t) rows << lg;
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x; x < total;
       x += (size_t) gridDim.x * blockDim.x)
    {
      const size_t row = x >> lg, e = x & (((size_t) 1 << lg) - 1);
      const int i = (int) (row % P);
      const uint32_t p = pr[i];
      const uint2 f = sc[((size_t) i * (K + 1) + lg) * 2 + (nmul ? 1 : 0)];
      uint32_t *v = res + row * rowlen + e;
      *v = rns_red (rns_shoup (*v, f.x, f.y, p), p);
    }
}

/* B shared: polynomial j of A times polynomial j / SHARE of B (P rows
   each) */
__global__ void
k_mul (uint32_t *r, const uint32_t *a, const uint32_t *b, size_t rowlen,
       int rows, int P, int lg, int share, const uint32_t *pr,
       const uint32_t *pinv)
{
  const size_t total = (size_t) rows << lg;
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x; x < total;
       x += (size_t) gridDim.x * blockDim.x)
    {
      const size_t row = x >> lg, e = x & (((size_t) 1 << lg) - 1);
      const int i = (int) (row % P);
      const size_t off = row * rowlen + e;
      const size_t boff = (row / P / share * P + i) * rowlen + e;
      r[off] = rns_mont (a[off], b[boff], pr[i], pinv[i]);
    }
}

/* R += A B (Montgomery), all in [0, 2p) */
__global__ void
k_muladd (uint32_t *r, const uint32_t *a, const uint32_t *b, size_t rowlen,
          int rows, int P, int lg, const uint32_t *pr, const uint32_t *pinv)
{
  const size_t total = (size_t) rows << lg;
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x; x < total;
       x += (size_t) gridDim.x * blockDim.x)
    {
      const size_t row = x >> lg, e = x & (((size_t) 1 << lg) - 1);
      const int i = (int) (row % P);
      const size_t off = row * rowlen + e;
      const uint32_t p2 = 2 * pr[i];
      const uint32_t v = r[off] + rns_mont (a[off], b[off], pr[i], pinv[i]);
      r[off] = v >= p2 ? v - p2 : v;
    }
}

/* ---- host ------------------------------------------------------------- */

static uint64_t
mulmod64 (uint64_t a, uint64_t b, uint64_t m)
{
  return (uint64_t) ((unsigned __int128) a * b % m);
}

static uint64_t
powmod64 (uint64_t b, uint64_t e, uint64_t m)
{
  uint64_t r = 1;
  b %= m;
  while (e)
    {
      if (e & 1)
        r = mulmod64 (r, b, m);
      b = mulmod64 (b, b, m);
      e >>= 1;
    }
  return r;
}

static bool
is_prime32 (uint32_t n)
{
  if (n < 2)
    return false;
  for (uint32_t q : { 2u, 3u, 5u, 7u, 11u, 13u })
    if (n % q == 0)
      return n == q;
  uint32_t d = n - 1;
  int s = 0;
  while ((d & 1) == 0)
    {
      d >>= 1;
      s++;
    }
  for (uint32_t a : { 2u, 3u, 5u, 7u })   /* exact below 3.2e9 */
    {
      uint64_t x = powmod64 (a, d, n);
      if (x == 1 || x == n - 1)
        continue;
      bool comp = true;
      for (int r = 1; r < s && comp; r++)
        {
          x = mulmod64 (x, x, n);
          if (x == n - 1)
            comp = false;
        }
      if (comp)
        return false;
    }
  return true;
}

/* a generator of the 2^K-th roots of unity mod p = c 2^K + 1 */
static uint32_t
root_of_unity (uint32_t p, int K)
{
  const uint32_t c = (p - 1) >> K;
  std::vector<uint32_t> f;
  uint32_t m = c;
  for (uint32_t q = 3; q * q <= m; q += 2)
    if (m % q == 0)
      {
        f.push_back (q);
        while (m % q == 0)
          m /= q;
      }
  if (m > 1 && m % 2)
    f.push_back (m);
  f.push_back (2);
  for (uint32_t g = 2;; g++)
    {
      bool ok = true;
      for (uint32_t q : f)
        ok = ok && powmod64 (g, (p - 1) / q, p) != 1;
      if (ok)
        return (uint32_t) powmod64 (g, c, p);
    }
}

static uint2
shoup_pair (uint32_t w, uint32_t p)
{
  return make_uint2 (w, (uint32_t) (((uint64_t) w << 32) / p));
}

/* gpu_rns_oom_throw's switch (one process-wide flag: the GPU code runs on
   one host thread) */
static int rns_oom_throw = 0;

void
gpu_rns_oom_throw (int on)
{
  rns_oom_throw = on;
}

/* *P <- cudaMalloc (BYTES).  Out of memory with gpu_rns_oom_throw on:
   clear the error (so that a later cudaGetLastError does not report it)
   and throw gpu_oom; any other failure exits as CUDA_CHECK does. */
static void
rns_malloc (void **p, size_t bytes, int line)
{
  cudaError_t e = cudaMalloc (p, bytes);
  if (e == cudaErrorMemoryAllocation && rns_oom_throw)
    {
      (void) cudaGetLastError ();
      *p = NULL;
      throw gpu_oom ();
    }
  cuda_check (e, "cudaMalloc", __FILE__, line);
}

template<class T>
static T *
upload (gpu_rns *R, const std::vector<T> &h)
{
  T *d;
  rns_malloc ((void **) &d, h.size () * sizeof (T), __LINE__);
  CUDA_CHECK (cudaMemcpy (d, h.data (), h.size () * sizeof (T),
                          cudaMemcpyHostToDevice));
  R->dev.push_back (d);
  return d;
}

static void
to_limbs (uint32_t *w, int n, const mpz_t a)
{
  size_t cnt = 0;
  memset (w, 0, n * sizeof (uint32_t));
  assert (mpz_sgn (a) >= 0 && mpz_sizeinbase (a, 2) <= 32 * (size_t) n);
  mpz_export (w, &cnt, -1, sizeof (uint32_t), 0, 0, a);
}

/* The primes for N (NL limbs) and transforms up to 2^LG_WANT: the largest
   K <= LG_WANT with enough of them, M = prod p > 2^(KV+1+EXTRA) Bn^2 with
   the inputs below Bn: a convolution value is then below 2^KV Bn^2 < M / 2,
   what the CRT's alpha needs (see the top), with EXTRA bits to spare (sums
   of products).  P and PM (their product) are set; returns K, the primes'
   order, and *KVP, the longest transform (KV > K: twisted, only if
   TWIST_OK). */
static int
rns_primes (const mpz_t N, int nl, int lg_want, int below_2n,
            std::vector<uint32_t> &p, mpz_t Pm, int extra, int twist_ok,
            int *KVp)
{
  mpz_t T, Bn;
  mpz_inits (T, Bn, NULL);
  if (below_2n)
    mpz_mul_2exp (Bn, N, 1);
  else
    mpz_setbit (Bn, 32 * (size_t) nl);
  /* Twisted transforms (see the top) when there are too few primes of
     order 2^lg_want (TWIST_OK): primes of a lower order K >= 8 (the
     four-step rows, 2^min (K, 14), must be k_ntt_rad's) with
     lg_want - K <= RNS_TWMAX, enough of them for lg_want's convolutions.
     GMPECM_RNS_TWIST=t (development, tests): primes of order at most
     max (lg_want - t, 8) even if there are enough of a higher one;
     GMPECM_RNS_TWIST=0: no twisted transforms (the old limit). */
  int K, KV = 0;
  int kstart = lg_want, twok = twist_ok;
  if (twist_ok)
    {
      const char *env = getenv ("GMPECM_RNS_TWIST");
      if (env != NULL && atoi (env) > 0 && lg_want > 8)
        kstart = std::max (lg_want - atoi (env), 8);
      else if (env != NULL && atoi (env) <= 0)
        twok = 0;
    }
  for (K = kstart; K >= 1; K--)
    {
      const bool twist = K < lg_want && twok && K >= 8
                         && lg_want - K <= RNS_TWMAX;
      KV = twist ? lg_want : K;
      p.clear ();
      mpz_set_ui (Pm, 1);
      mpz_mul (T, Bn, Bn);
      mpz_mul_2exp (T, T, KV + 1 + extra);
      bool enough = false;
      for (uint32_t c = (RNS_PLIM - 2) >> K; c >= 1 && !enough; c--)
        {
          const uint32_t q = (c << K) | 1;
          if (q >= RNS_PLIM || !is_prime32 (q))
            continue;
          p.push_back (q);
          mpz_mul_ui (Pm, Pm, q);
          enough = mpz_cmp (Pm, T) > 0;
        }
      if (enough)
        break;
    }
  mpz_clears (T, Bn, NULL);
  *KVp = KV;
  return K;
}

/* the K gpu_rns_create (N, LG_WANT, BELOW_2N, EXTRA, 0) would pick (no
   twisted transforms), without a GPU */
int
gpu_rns_lg_for (const mpz_t N, int lg_want, int below_2n, int extra)
{
  std::vector<uint32_t> p;
  mpz_t Pm;
  int KV;
  mpz_init (Pm);
  int K = rns_primes (N, (int) ((mpz_sizeinbase (N, 2) + 4 + 31) / 32),
                      lg_want, below_2n, p, Pm, extra, 0, &KV);
  mpz_clear (Pm);
  return K;
}

gpu_rns *
gpu_rns_create (const mpz_t N, int lg_want, int below_2n, int extra,
                int twist)
{
  gpu_rns *R = new gpu_rns;
  /* 4 spare bits: results below 2N, and sums of a few of them, fit */
  R->nl = (int) ((mpz_sizeinbase (N, 2) + 4 + 31) / 32);
  R->d_tmp = NULL;
  R->tmp_words = 0;

  /* the primes (see rns_primes) */
  mpz_t Pm;
  mpz_init (Pm);
  int KV;
  int K = rns_primes (N, R->nl, lg_want, below_2n, R->p, Pm, extra, twist,
                      &KV);
  assert (K >= 1);
  R->K = K;
  R->KV = KV;
  R->P = (int) R->p.size ();
  /* in-block transforms up to 2^14 (on an A10, 2^14 in a block is faster
     than four-step 2 x 2^13; the four-step rows stay 2^13), and as long as
     a row of them fits in a block's shared memory (2^13 below sm70: 48K) */
  {
    int dev, optin = 0;
    CUDA_CHECK (cudaGetDevice (&dev));
    CUDA_CHECK (cudaDeviceGetAttribute (&optin,
                    cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    R->smem_max = optin > 48 * 1024 ? (size_t) optin : 48 * 1024;
  }
  R->base = K < 14 ? K : 14;
  while (R->base > 1 && ((size_t) 4 << R->base) > R->smem_max)
    R->base--;
  const int P = R->P, nl = R->nl, base = R->base;

  /* transform tables and scales */
  std::vector<uint32_t> pinv (P);
  std::vector<uint32_t> ws ((size_t) P << base, 0), wsi (ws.size (), 0);
  std::vector<uint2> tlo ((size_t) P << base), tloi (tlo.size ());
  std::vector<uint2> thi ((size_t) P << (K - base)), thii (thi.size ());
  std::vector<uint2> sc ((size_t) P * (KV + 1) * 2);
  const int ntw = KV - K;
  std::vector<std::vector<uint32_t> > wsr (ntw + 1), wsir (ntw + 1);
  for (int t = 1; t <= ntw; t++)
    {
      wsr[t].assign ((size_t) P << base, 0);
      wsir[t].assign ((size_t) P << base, 0);
    }
  std::vector<uint32_t> twc ((size_t) P * (RNS_TWMAX + 1), 0);
  const int sl = std::min (base, 13);
  const int ncol = std::max (0, std::min (KV - sl, getenv ("GMPECM_RNS_NCOL")
                                           ? atoi (getenv ("GMPECM_RNS_NCOL"))
                                           : 5));
  /* the tables need roots of order 2^(sl + c) (twisted: c <= K - sl) */
  const int ntc = std::max (0, std::min (std::min (ncol, 3), K - sl));
  R->split = sl;
  R->ncol = ncol;
  R->ntc = ntc;
  std::vector<uint32_t> tc (((size_t) P * ntc) << sl), tci (tc.size ());
  for (int i = 0; i < P; i++)
    {
      const uint32_t p = R->p[i];
      uint32_t inv = p;
      for (int r = 0; r < 5; r++)
        inv *= 2 - p * inv;
      pinv[i] = 0 - inv;
      const uint32_t w = root_of_unity (p, K);
      const uint32_t wi = (uint32_t) powmod64 (w, p - 2, p);
      const uint32_t wbase = (uint32_t) powmod64 (w, 1ull << (K - base), p);
      const uint32_t wbasei = (uint32_t) powmod64 (wi, 1ull << (K - base), p);
      const uint64_t r32 = (1ull << 32) % p;
      for (int s = 0; s < base; s++)
        {
          /* stage s: powers of w_b^(2^(base-1-s)), in Montgomery form */
          const uint64_t ws1 = powmod64 (wbase, 1ull << (base - 1 - s), p);
          const uint64_t wsi1 = powmod64 (wbasei, 1ull << (base - 1 - s), p);
          uint64_t x = r32, y = r32;
          for (size_t k = 0; k < ((size_t) 1 << s); k++)
            {
              ws[((size_t) i << base) + ((size_t) 1 << s) + k] = (uint32_t) x;
              wsi[((size_t) i << base) + ((size_t) 1 << s) + k] = (uint32_t) y;
              x = x * ws1 % p;
              y = y * wsi1 % p;
            }
          /* twisted: index k rounded down to a multiple of 2^t */
          for (int t = 1; t <= ntw; t++)
            for (size_t k = 0; k < ((size_t) 1 << s); k++)
              {
                const size_t kr = k & ~(((size_t) 1 << t) - 1);
                const size_t o = ((size_t) i << base) + ((size_t) 1 << s);
                wsr[t][o + k] = ws[o + kr];
                wsir[t][o + k] = wsi[o + kr];
              }
        }
      for (int t = 0; t <= RNS_TWMAX; t++)
        twc[(size_t) i * (RNS_TWMAX + 1) + t]   /* 2^-2t 2^32 mod p */
          = (uint32_t) mulmod64 (powmod64 ((p + 1) / 2, 2 * t, p),
                                 (1ull << 32) % p, p);
      uint64_t x = 1, y = 1;
      for (size_t j = 0; j < ((size_t) 1 << base); j++)
        {
          tlo[((size_t) i << base) + j] = shoup_pair ((uint32_t) x, p);
          tloi[((size_t) i << base) + j] = shoup_pair ((uint32_t) y, p);
          x = x * w % p;
          y = y * wi % p;
        }
      const uint64_t wh = powmod64 (w, 1ull << base, p);
      const uint64_t whi = powmod64 (wi, 1ull << base, p);
      x = y = 1;
      for (size_t j = 0; j < ((size_t) 1 << (K - base)); j++)
        {
          thi[((size_t) i << (K - base)) + j] = shoup_pair ((uint32_t) x, p);
          thii[((size_t) i << (K - base)) + j] = shoup_pair ((uint32_t) y, p);
          x = x * wh % p;
          y = y * whi % p;
        }
      /* k_ntt_cols: w_(sl+c)^j = w^(j 2^(K-sl-c)) */
      for (int c = 1; c <= ntc; c++)
        {
          const uint64_t a = powmod64 (w, 1ull << (K - sl - c), p);
          const uint64_t ai = powmod64 (wi, 1ull << (K - sl - c), p);
          x = y = r32;
          for (size_t j = 0; j < ((size_t) 1 << sl); j++)
            {
              tc[(((size_t) i * ntc + c - 1) << sl) + j] = (uint32_t) x;
              tci[(((size_t) i * ntc + c - 1) << sl) + j] = (uint32_t) y;
              x = x * a % p;
              y = y * ai % p;
            }
        }
      const uint64_t inv2 = (p + 1) / 2;
      for (int lg = 0; lg <= KV; lg++)
        {
          const uint64_t f = powmod64 (inv2, lg, p);
          sc[((size_t) i * (KV + 1) + lg) * 2] = shoup_pair ((uint32_t) f, p);
          sc[((size_t) i * (KV + 1) + lg) * 2 + 1]
            = shoup_pair ((uint32_t) (f * r32 % p), p);
        }
    }

  /* conversion tables */
  std::vector<uint32_t> pw ((size_t) nl * P), pw64 ((size_t) nl * P), r64 (P),
                        A ((size_t) P * nl), Bm (nl), Nl (nl);
  std::vector<uint2> minv (P);
  std::vector<unsigned long long> ip (P);
  mpz_t Mi, t, R64;
  mpz_inits (Mi, t, R64, NULL);
  mpz_setbit (R64, 64);
  for (int i = 0; i < P; i++)
    {
      const uint32_t p = R->p[i];
      r64[i] = (uint32_t) mulmod64 ((1ull << 32) % p, (1ull << 32) % p, p);
      uint64_t x = 1;
      for (int j = 0; j < nl; j++)
        {
          pw[(size_t) j * P + i] = (uint32_t) x;
          pw64[(size_t) j * P + i] = (uint32_t) mulmod64 (x, r64[i], p);
          x = (x << 32) % p;
        }
      mpz_divexact_ui (Mi, Pm, p);
      const uint32_t mip = (uint32_t) mpz_fdiv_ui (Mi, p);
      minv[i] = shoup_pair ((uint32_t) powmod64 (mip, p - 2, p), p);
      ip[i] = (unsigned long long) ((((unsigned __int128) 1) << 63) / p);
      mpz_mul (t, Mi, R64);
      mpz_mod (t, t, N);
      to_limbs (&A[(size_t) i * nl], nl, t);
    }
  mpz_mul (t, Pm, R64);
  mpz_neg (t, t);
  mpz_mod (t, t, N);
  to_limbs (Bm.data (), nl, t);
  to_limbs (Nl.data (), nl, N);
  {
    uint64_t n0 = Nl[0] | (nl > 1 ? (uint64_t) Nl[1] << 32 : 0);
    uint64_t inv = n0;
    for (int r = 0; r < 6; r++)
      inv *= 2 - n0 * inv;
    R->ninv = 0 - inv;
  }
  mpz_clears (Mi, t, R64, Pm, NULL);

  /* if an upload throws gpu_oom (gpu_rns_oom_throw), free the tables
     uploaded so far and R itself as the exception leaves; disarmed (R
     NULL) once every table is there */
  struct create_guard
  {
    gpu_rns *R;
    ~create_guard ()
    {
      if (R != NULL)
        {
          for (void *d : R->dev)
            cudaFree (d);
          delete R;
        }
    }
  } guard = { R };

  R->d_p = upload (R, R->p);
  R->d_pinv = upload (R, pinv);
  R->d_ws = upload (R, ws);
  R->d_wsi = upload (R, wsi);
  R->d_tlo = upload (R, tlo);
  R->d_tloi = upload (R, tloi);
  R->d_thi = upload (R, thi);
  R->d_thii = upload (R, thii);
  R->d_tc = ntc > 0 ? upload (R, tc) : NULL;
  R->d_tci = ntc > 0 ? upload (R, tci) : NULL;
  R->d_sc = upload (R, sc);
  for (int t = 0; t <= RNS_TWMAX; t++)
    {
      R->d_wsr[t] = t >= 1 && t <= ntw ? upload (R, wsr[t]) : NULL;
      R->d_wsir[t] = t >= 1 && t <= ntw ? upload (R, wsir[t]) : NULL;
    }
  R->d_tw = upload (R, twc);
  {
    std::vector<uint2> sct (sc.size ());
    for (int i = 0; i < P; i++)
      for (size_t j = 0; j < (size_t) (KV + 1) * 2; j++)
        {
          const size_t e = (size_t) i * (KV + 1) * 2 + j;
          sct[e] = shoup_pair ((uint32_t) mulmod64 (sc[e].x, minv[i].x,
                                                    R->p[i]), R->p[i]);
        }
    R->d_sct = upload (R, sct);
  }
  R->d_pow = upload (R, pw);
  R->d_pow64 = upload (R, pw64);
  R->d_r64 = upload (R, r64);
  {
    std::vector<uint4> rr (P);
    for (int i = 0; i < P; i++)
      {
        const uint32_t p = R->p[i];
        const uint2 a = shoup_pair ((uint32_t) ((1ull << 32) % p), p);
        const uint2 b = shoup_pair (r64[i], p);
        rr[i] = make_uint4 (a.x, a.y, b.x, b.y);
      }
    R->d_rr = upload (R, rr);
  }
  R->d_minv = upload (R, minv);
  R->d_ip = upload (R, ip);
  R->d_A = upload (R, A);
  R->d_B = upload (R, Bm);
  R->d_N = upload (R, Nl);
  {
    std::vector<uint32_t> N2 (nl);
    uint32_t cy = 0;
    for (int w = 0; w < nl; w++)
      {
        N2[w] = (Nl[w] << 1) | cy;
        cy = Nl[w] >> 31;
      }
    R->d_N2 = upload (R, N2);
  }
  {
    const int nl4 = (nl + 3) & ~3;
    std::vector<uint32_t> A4 ((size_t) R->P * nl4, 0), B4 (nl4, 0), N4 (nl4, 0);
    for (int i = 0; i < R->P; i++)
      for (int w = 0; w < nl; w++)
        A4[(size_t) i * nl4 + w] = A[(size_t) i * nl + w];
    for (int w = 0; w < nl; w++)
      {
        B4[w] = Bm[w];
        N4[w] = Nl[w];
      }
    R->d_A4 = upload (R, A4);
    R->d_B4 = upload (R, B4);
    R->d_N4 = upload (R, N4);
  }
  guard.R = NULL;
  return R;
}

void
gpu_rns_destroy (gpu_rns *R)
{
  if (rns_prof.on > 0)
    {
      static const char *name[RP_COUNT] = { "from_z", "to_z", "ntt", "mul",
                                            "Z/N" };
      printf ("RNS kernels:");
      for (int i = 0; i < RP_COUNT; i++)
        printf (" %s %.1f ms (%ld calls)", name[i], rns_prof.ms[i],
                rns_prof.calls[i]);
      printf ("\n");
      for (int i = 0; i < RP_ZN; i++)
        {
          printf ("  %s by log2 length:", name[i]);
          for (int l = 0; l < 32; l++)
            if (rns_prof.msl[i][l] > 0)
              printf (" %d: %.1f", l, rns_prof.msl[i][l]);
          printf ("\n");
        }
    }
  for (void *d : R->dev)
    CUDA_CHECK (cudaFree (d));
  if (R->d_tmp != NULL)
    CUDA_CHECK (cudaFree (R->d_tmp));
  delete R;
}

int gpu_rns_primes (const gpu_rns *R) { return R->P; }
const uint32_t *gpu_rns_dev_N (const gpu_rns *R) { return R->d_N; }
int gpu_rns_lg (const gpu_rns *R) { return R->KV; }
int gpu_rns_native_lg (const gpu_rns *R) { return R->K; }
int gpu_rns_limbs (const gpu_rns *R) { return R->nl; }

/* grid y for a loop over N items */
static unsigned
gy (size_t n)
{
  return (unsigned) std::min (n, (size_t) 65535);
}

static unsigned
flat_blocks (size_t items)
{
  return (unsigned) std::max ((size_t) 1,
                              std::min ((size_t) 1 << 16, (items + 255) / 256));
}

/* RN (at most MAXRN) for the conversions' matrix products (cv_mac) with N
   columns: the fewest column slots ceil (N / 8 RN) 8 RN, the larger RN on
   a tie */
static int
cv_rn (int n, int maxrn)
{
  int best = maxrn;
  for (int rn = maxrn - 2; rn >= 3; rn -= 2)
    if ((n + 8 * rn - 1) / (8 * rn) * rn
        < (n + 8 * best - 1) / (8 * best) * best)
      best = rn;
  return best;
}

static void
from_z (gpu_rns *R, uint32_t *res, size_t rowlen, const uint32_t *a,
        size_t sa, size_t C, int B, size_t one_at, bool pad = true)
{
  const int th = 64;
  dim3 grid ((unsigned) ((rowlen + RNS_CT - 1) / RNS_CT),
             (unsigned) ((R->P + th - 1) / th), gy (B));
  rns_prof.lg = 0;
  while (((size_t) 1 << rns_prof.lg) < rowlen)
    rns_prof.lg++;
  rp_begin ();
  if (getenv ("GMPECM_RNS_OLDFROMZ") == NULL)
    {
      const size_t total = C * (size_t) B;
      assert (total < ((size_t) 1 << 32));
      if (total > 0)
        {
          const int rnp = std::max (3, (R->P + 7) / 8);
          if (R->nl <= CV_TK && rnp <= 9
              && getenv ("GMPECM_RNS_OLDFROMZMM") == NULL)
            {
              /* persistent blocks, a few per SM (as many as would be
                 resident were measured to be no faster than 4) */
              static int sms = 0;
              if (sms == 0)
                {
                  int dev;
                  CUDA_CHECK (cudaGetDevice (&dev));
                  CUDA_CHECK (cudaDeviceGetAttribute (
                      &sms, cudaDevAttrMultiProcessorCount, dev));
                }
              const unsigned nb = (unsigned) std::min (
                  (total + CV_TM - 1) / CV_TM, (size_t) sms * 4);
#define FROM_Z_P(RN) \
  case RN:                                                                   \
    k_from_z_p<RN><<<nb, 256>>> (res, rowlen, a, sa, (uint32_t) C,           \
                                 (uint32_t) total, R->nl, R->P, R->d_p,      \
                                 R->d_pinv, R->d_pow64);                     \
    break
              switch (rnp)
                {
                FROM_Z_P (3); FROM_Z_P (4); FROM_Z_P (5); FROM_Z_P (6);
                FROM_Z_P (7); FROM_Z_P (8); FROM_Z_P (9);
                }
#undef FROM_Z_P
            }
          else
            {
          const int rn = cv_rn (R->P, 9);
          dim3 g2 ((unsigned) ((total + CV_TM - 1) / CV_TM),
                   (unsigned) ((R->P + 8 * rn - 1) / (8 * rn)));
#define FROM_Z_MM(RN) \
  k_from_z_mm<RN><<<g2, 256>>> (res, rowlen, a, sa, (uint32_t) C,           \
                                (uint32_t) total, R->nl, R->P, R->d_p,     \
                                R->d_pinv, R->d_pow64)
          if (rn == 3)
            FROM_Z_MM (3);
          else if (rn == 5)
            FROM_Z_MM (5);
          else if (rn == 7)
            FROM_Z_MM (7);
          else
            FROM_Z_MM (9);
#undef FROM_Z_MM
            }
        }
      if (rowlen > C && pad)
        k_from_z_pad<<<flat_blocks ((size_t) B * R->P * (rowlen - C)), 256>>> (
            res, rowlen, C, (size_t) B * R->P, one_at);
    }
  else
    k_from_z<<<grid, th>>> (res, rowlen, a, sa, C, B, R->nl, R->P, R->d_p,
                            R->d_pow, R->d_rr, one_at);
  CUDA_CHECK (cudaGetLastError ());
  rp_end (RP_FROM_Z);
}

void
gpu_rns_from_z (gpu_rns *R, uint32_t *res, size_t rowlen, const uint32_t *a,
                size_t sa, size_t C, int B)
{
  from_z (R, res, rowlen, a, sa, C, B, ~(size_t) 0);
}

/* RN for k_to_z_mm's N4 columns: one column block if it can (each block
   reloads the residues), the narrowest that holds them (RN 1 or 2 for up
   to 8 or 16 limbs: at RN 3 two thirds of a 200-bit number's products
   were zero columns, 3 % of stage 2 at c60); above 56 limbs the fewest
   column slots ceil (N4 / 8 RN) 8 RN, the larger RN on a tie */
static int
tz_rn (int n4)
{
  if (n4 <= 56)
    return (n4 + 7) / 8;
  int best = 7;
  for (int rn = 6; rn >= 3; rn--)
    if ((n4 + 8 * rn - 1) / (8 * rn) * rn
        < (n4 + 8 * best - 1) / (8 * best) * best)
      best = rn;
  return best;
}

/* to_z by k_to_z_mm */
/* to_z can add (gpu_rns_add): the reduction below 2N needs the whole
   number in one column block of k_to_z_mm */
static bool
tz_add_ok (const gpu_rns *R)
{
  const int nl4 = (R->nl + 3) & ~3;
  return R->nl >= 2 && nl4 <= 8 * tz_rn (nl4) && R->P < (1 << 17)
         && getenv ("GMPECM_RNS_OLDTOZ") == NULL
         && getenv ("GMPECM_RNS_NOADD") == NULL;
}

static bool
to_z_mm (gpu_rns *R, uint32_t *a, size_t sc, const uint32_t *res,
         size_t rowlen, size_t C, int B, int sub1, int pre,
         const gpu_rns_add *add)
{
  const size_t total = C * (size_t) B;
  assert (total < ((size_t) 1 << 32) && R->P < (1 << 18));
  const int nl4 = (R->nl + 3) & ~3, rn = tz_rn (nl4);
  gpu_rns_add ad = gpu_rns_add ();
  if (add != NULL)
    {
      if (!tz_add_ok (R))
        return false;
      ad = *add;
    }
  if (total == 0)
    return true;
  const unsigned blocks = (unsigned) ((total + CV_TM - 1) / CV_TM);
#define TO_Z_MM(RN) \
  case RN:                                                                   \
    k_to_z_mm<RN><<<blocks, 256>>> (a, sc, res, rowlen, (uint32_t) C,        \
                                    (uint32_t) total, R->nl, R->P, R->d_p,   \
                                    R->d_minv, R->d_ip, R->d_A4, R->d_B4,    \
                                    R->d_N4, R->ninv, sub1, pre, ad,         \
                                    R->d_N2);                                \
    break
  switch (rn)
    {
    TO_Z_MM (1); TO_Z_MM (2); TO_Z_MM (3); TO_Z_MM (4); TO_Z_MM (5);
    TO_Z_MM (6); TO_Z_MM (7);
    }
#undef TO_Z_MM
  return true;
}

static bool
to_z (gpu_rns *R, uint32_t *a, size_t sc, const uint32_t *res, size_t rowlen,
      size_t C, int B, int sub1, int pre, const gpu_rns_add *add = NULL)
{
  const size_t smem = (size_t) R->nl * 8 + (size_t) R->nl * 4
                      + (size_t) (R->nl + 3) * 4 + (size_t) R->P * 4;
  static size_t smem_set = 0;
  if (smem > 48 * 1024 && smem > smem_set)
    {
      CUDA_CHECK (cudaFuncSetAttribute (k_to_z,
                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
      smem_set = smem;
    }
  if (getenv ("GMPECM_RNS_OLDTOZ") == NULL && R->nl >= 2)
    {
      rns_prof.lg = 0;
      while (((size_t) 1 << rns_prof.lg) < rowlen)
        rns_prof.lg++;
      if (add != NULL && !tz_add_ok (R))
        add = NULL;               /* not possible: without it */
      rp_begin ();
      const bool done = to_z_mm (R, a, sc, res, rowlen, C, B, sub1, pre,
                                 add);
      CUDA_CHECK (cudaGetLastError ());
      rp_end (RP_TO_Z);
      return done && add != NULL;
    }
  if (add != NULL)
    {
      to_z (R, a, sc, res, rowlen, C, B, sub1, pre);
      return false;
    }
  /* thread per coefficient, if P residues of 32 of them fit in shared
     memory */
  int tb = 128;
  while (tb > 32 && (size_t) tb * R->P * 4 > 48 * 1024)
    tb /= 2;
  const size_t tsmem = (size_t) tb * R->P * 4;
  static size_t tsmem_set = 0;
  if (tsmem <= R->smem_max && R->nl >= 2)
    {
      if (tsmem > 48 * 1024 && tsmem > tsmem_set)
        {
          CUDA_CHECK (cudaFuncSetAttribute (k_to_z_t,
                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                      (int) tsmem));
          tsmem_set = tsmem;
        }
      const size_t total = C * (size_t) B;
      rns_prof.lg = 0;
      while (((size_t) 1 << rns_prof.lg) < rowlen)
        rns_prof.lg++;
      rp_begin ();
      k_to_z_t<<<(unsigned) ((total + tb - 1) / tb), tb, tsmem>>> (
          a, sc, res, rowlen, C, B, R->nl, R->P, R->d_p, R->d_minv, R->d_ip,
          R->d_A4, R->d_B4, R->d_N4, R->ninv, sub1, pre);
      CUDA_CHECK (cudaGetLastError ());
      rp_end (RP_TO_Z);
      return false;
    }
  dim3 grid ((unsigned) C, gy (B));
  rp_begin ();
  k_to_z<<<grid, 128, smem>>> (a, sc, res, rowlen, B, R->nl, R->P, R->d_p,
                               R->d_minv, R->d_ip, R->d_A, R->d_B, R->d_N,
                               R->ninv, sub1, pre);
  CUDA_CHECK (cudaGetLastError ());
  rp_end (RP_TO_Z);
  return false;
}

void
gpu_rns_to_z (gpu_rns *R, uint32_t *a, size_t sc, const uint32_t *res,
              size_t rowlen, size_t C, int B)
{
  to_z (R, a, sc, res, rowlen, C, B, 0, 0);
}

/* to_z of the result of an inverse transform scaled by d_sct (the t_i) */
static bool
to_z_t (gpu_rns *R, uint32_t *a, size_t sc, const uint32_t *res,
        size_t rowlen, size_t C, int B, int sub1 = 0,
        const gpu_rns_add *add = NULL)
{
  return to_z (R, a, sc, res, rowlen, C, B, sub1, 1, add);
}

static void
ntt_sub (gpu_rns *R, uint32_t *res, size_t rowlen, int rows, int mlg,
         size_t nsub, size_t qstep, size_t stride, int inv,
         ntt_fuse f = ntt_fuse (), const uint32_t *wt = NULL)
{
  /* WT: a twisted transform's rounded table (d_wsr / d_wsir), every
     twiddle loaded from it */
  assert (wt == NULL || mlg > 7);
  /* the fused work must have a kernel that does it (see below) */
  assert ((f.tlo == NULL || mlg <= 7)
          && (f.sc == NULL || mlg >= 1));
  if (mlg == 0)
    return;                     /* length 1: nothing to do */
  const int half = 1 << (mlg - 1);
  if (mlg <= 7 && (f.tlo != NULL || mlg <= 5))
    {
      const int spb = 256 / half;
      const size_t nseg = nsub * (size_t) rows;
      const unsigned blocks = (unsigned) std::min ((size_t) 1 << 20,
                                                   (nseg + spb - 1) / spb);
      k_ntt_small<<<blocks, 256, (size_t) spb * 4 << mlg>>> (
          res, rowlen, rows, R->P, mlg, nsub, qstep, stride, R->base, R->d_p,
          R->d_pinv, inv ? R->d_wsi : R->d_ws, inv, f);
      CUDA_CHECK (cudaGetLastError ());
      return;
    }
  if (getenv ("GMPECM_RNS_RADIX2") == NULL)
    {
      const size_t m = (size_t) 1 << mlg;
      /* threads per row (measured on an A10): 256, 512 for 2^13; short
         rows several to a block, at least 128 threads */
      const int th = (int) std::min (mlg >= 14 ? (size_t) 1024 : mlg >= 13 ? (size_t) 512 : 256, m / 8);
      const int rpb = th >= 128 ? 1 : 128 / th;
      dim3 grid ((unsigned) nsub, gy ((rows + rpb - 1) / rpb));
      const size_t smem = (size_t) m * 4 * rpb;
      /* the kernel: 0 ordinary, twisted -1 (TAB) or T (TAB and the
         products of f.mulb) */
      const int kt = wt == NULL ? 0 : f.mulb != NULL ? f.tlg : -1;
      static size_t smem_set[6] = { 0, 0, 0, 0, 0, 0 };
      if (smem > 48 * 1024 && smem > smem_set[kt + 1])
        {
#define NTT_RAD_ATTR(TW) \
  case TW:                                                                   \
    CUDA_CHECK (cudaFuncSetAttribute (k_ntt_rad<TW>,                         \
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));   \
    break
          switch (kt)
            {
            NTT_RAD_ATTR (0); NTT_RAD_ATTR (-1); NTT_RAD_ATTR (1);
            NTT_RAD_ATTR (2); NTT_RAD_ATTR (3); NTT_RAD_ATTR (4);
            }
#undef NTT_RAD_ATTR
          smem_set[kt + 1] = smem;
        }
#define NTT_RAD(TW) \
  case TW:                                                                   \
    k_ntt_rad<TW><<<grid, dim3 (th, rpb), smem>>> (                          \
        res, rowlen, rows, R->P, mlg, qstep, stride, R->base, R->d_p,        \
        R->d_pinv, wt != NULL ? wt : inv ? R->d_wsi : R->d_ws, inv, f);      \
    break
      switch (kt)
        {
        NTT_RAD (0); NTT_RAD (-1); NTT_RAD (1); NTT_RAD (2); NTT_RAD (3);
        NTT_RAD (4);
        }
#undef NTT_RAD
      CUDA_CHECK (cudaGetLastError ());
      return;
    }
  assert (f.tlo == NULL && f.sc == NULL);
  const int th = half > 256 ? 256 : half;
  dim3 grid ((unsigned) nsub, gy (rows));
  {
    static size_t sub_set = 0;
    const size_t smem = (size_t) 4 << mlg;
    if (smem > 48 * 1024 && smem > sub_set)
      {
        CUDA_CHECK (cudaFuncSetAttribute (k_ntt_sub,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        sub_set = smem;
      }
  }
  k_ntt_sub<<<grid, th, (size_t) 4 << mlg>>> (res, rowlen, rows, R->P, mlg,
                                              qstep, stride, R->base, R->d_p,
                                              R->d_pinv,
                                              wt != NULL ? wt
                                              : inv ? R->d_wsi : R->d_ws, inv);
  CUDA_CHECK (cudaGetLastError ());
}

/* the column pass of a four-step transform: by k_ntt_cols (C <= ncol,
   with the twiddle), else ntt_sub */
static void
ntt_cols (gpu_rns *R, uint32_t *res, size_t rowlen, int rows, int r1lg,
          size_t R2, int inv, const ntt_fuse &ft)
{
  if (ft.tlo == NULL || r1lg > R->ncol || R2 != ((size_t) 1 << R->split)
      || getenv ("GMPECM_RNS_OLDCOLS") != NULL)
    {
      ntt_sub (R, res, rowlen, rows, r1lg, R2, 1, R2, inv, ft);
      return;
    }
  const unsigned blocks = flat_blocks ((size_t) rows << R->split);
  ntt_fuse fr = ft;
  fr.rr = R->d_rr;
  const uint32_t *ws = inv ? R->d_wsi : R->d_ws;
  const uint32_t *tc = inv ? R->d_tci : R->d_tc;
#define NTT_COLS(C) \
  k_ntt_cols<C><<<blocks, 256>>> (res, rowlen, rows, R->P, R->base,      \
                                  R->split, R->d_p, R->d_pinv, ws, tc,     \
                                  R->ntc, inv, fr)
  if (r1lg == 1)
    NTT_COLS (1);
  else if (r1lg == 2)
    NTT_COLS (2);
  else if (r1lg == 3)
    NTT_COLS (3);
  else if (r1lg == 4)
    NTT_COLS (4);
  else
    NTT_COLS (5);
#undef NTT_COLS
  CUDA_CHECK (cudaGetLastError ());
}

static unsigned
gx (size_t len)
{
  return (unsigned) std::max ((size_t) 1, std::min ((size_t) 1024, len / 256));
}

/* the work folded into the first pass (FIRST's zon, nz, one_at for a
   forward transform, src, mulb, mshare for an inverse), or none (NULL);
   ntt_first_ok () says whether it can be */
static bool
ntt_first_ok ()
{
  static int ok = -1;
  if (ok < 0)
    ok = getenv ("GMPECM_RNS_RADIX2") == NULL
         && getenv ("GMPECM_RNS_NOFIRST") == NULL;
  return ok;
}

static int ntt_split (const gpu_rns *R, int lg);

/* length 2^lg's columns by k_ntt_c6: the rows' length 2^split (2^13, or
   2^14 = 2^base for 2^24) if so, else 0: 2^8 .. 2^10 columns
   (GMPECM_RNS_C6MIN=c: from 2^c, c >= 6, instead of k_ntt_small's 2^6,
   2^7 fused; development); GMPECM_RNS_OLDLONG: never (rows of 2^base,
   columns by ntt_sub and a twiddle pass, as before them) */
static int
ntt_c6 (const gpu_rns *R, int lg)
{
  static int old = -1;
  if (old < 0)
    old = getenv ("GMPECM_RNS_OLDLONG") != NULL
          || getenv ("GMPECM_RNS_RADIX2") != NULL;
  static int cmin = -1;
  if (cmin < 0)
    cmin = getenv ("GMPECM_RNS_C6MIN") != NULL
           ? std::max (6, atoi (getenv ("GMPECM_RNS_C6MIN"))) : 8;
  if (old || lg <= R->base)
    return 0;
  for (int sl = std::min (R->base, 13); sl <= R->base; sl++)
    {
      const int c = lg - sl;
      if (c >= cmin && c <= 10 && R->K >= c)
        return sl;
    }
  return 0;
}

static void
ntt_c6_pass (gpu_rns *R, uint32_t *res, size_t rowlen, int rows, int sl,
             int c, int pass, int inv, const ntt_fuse &f)
{
  const int c1 = c / 2, c2 = c - c1;
  const unsigned blocks
    = flat_blocks ((size_t) rows << (sl + (pass == 0 ? c2 : c1)));
  const uint32_t *ws = inv ? R->d_wsi : R->d_ws;
#define NTT_C6(C, PS) \
  k_ntt_c6<C, PS><<<blocks, 256>>> (res, rowlen, rows, R->P, R->base, sl,   \
                                    c1, c2, R->d_p, R->d_pinv, ws, inv, f)
  if (pass == 0)
    {
      if (c1 == 3)
        NTT_C6 (3, 0);
      else if (c1 == 4)
        NTT_C6 (4, 0);
      else
        NTT_C6 (5, 0);
    }
  else
    {
      if (c2 == 3)
        NTT_C6 (3, 1);
      else if (c2 == 4)
        NTT_C6 (4, 1);
      else
        NTT_C6 (5, 1);
    }
#undef NTT_C6
  CUDA_CHECK (cudaGetLastError ());
}

/* k_mul_tw's and tw_load's arguments for length 2^lg */
static tw_args
tw_make (const gpu_rns *R, int lg)
{
  tw_args g;
  g.tlo = R->d_tlo;
  g.thi = R->d_thi;
  g.rr = R->d_rr;
  g.twc = R->d_tw;
  g.K = R->K;
  g.base = R->base;
  g.split = ntt_split (R, lg);
  g.r1lg = lg - g.split;
  return g;
}

static void
ntt_ex (gpu_rns *R, uint32_t *res, size_t rowlen, int rows, int lg,
        int inv, int nmul, const ntt_fuse *first, bool cols_only = false,
        const uint2 *sct = NULL)
{
  if (sct == NULL)
    sct = R->d_sc;
  assert (lg <= R->KV && rows % R->P == 0);
  assert (first == NULL || ntt_first_ok ());
  /* twisted (lg above the primes' K): rows with the rounded tables, the
     four-step twiddle rounded, the product in an inverse's first pass
     k_mul_tw's */
  const int tw = lg > R->K ? lg - R->K : 0;
  ntt_fuse fx = ntt_fuse ();
  if (first != NULL)
    {
      fx.zon = first->zon;
      fx.nz = first->nz;
      fx.one_at = first->one_at;
      fx.src = first->src;
      fx.mulb = first->mulb;
      fx.mshare = first->mshare;
      fx.P = R->P;
    }
  rns_prof.lg = lg;
  rp_begin ();
  const int base = R->base;
  const size_t len = (size_t) 1 << lg;
  /* the scaling of an inverse transform in its last pass, the four-step
     twiddle in the column pass (the radix-2 fallback does neither) */
  const bool fuse = getenv ("GMPECM_RNS_RADIX2") == NULL;
  ntt_fuse fs = ntt_fuse ();
  fs.K = R->K;
  fs.KS = R->KV;
  fs.lg = lg;
  fs.nmul = nmul;
  if (inv && fuse && lg >= 1)
    fs.sc = sct;
  if (lg <= base)
    {
      ntt_fuse f1 = fs;
      f1.zon = fx.zon;
      f1.nz = fx.nz;
      f1.one_at = fx.one_at;
      f1.src = fx.src;
      f1.mulb = fx.mulb;
      f1.mshare = fx.mshare;
      f1.P = fx.P;
      ntt_sub (R, res, rowlen, rows, lg, 1, 0, 1, inv, f1);
    }
  else
    {
      /* rows of 2^13 (2^14 rows, one block per SM, are slower) and the
         twiddle in the column pass, if the columns are short enough for
         k_ntt_small; else (and in the radix-2 fallback) rows of 2^base
         and a twiddle pass */
      const int c6 = ntt_c6 (R, lg);
      const bool ftw = fuse && lg - std::min (base, 13) <= 7 && !c6;
      const int split = c6 ? c6 : ftw ? std::min (base, 13) : base;
      const int r1lg = lg - split;
      const size_t R1 = (size_t) 1 << r1lg, R2 = (size_t) 1 << split;
      ntt_fuse ft = fs;
      ft.r1lg = r1lg;
      ft.tw = tw;
      /* the twisted rows passes */
      ntt_fuse fr = ntt_fuse ();
      if (tw)
        {
          fr.tlg = fx.tlg = tw;
          fr.wz = R->d_ws;
          fx.wz = R->d_wsi;
          fx.twa = tw_make (R, lg);
        }
      if (ftw)
        {
          ft.tlo = inv ? R->d_tloi : R->d_tlo;
          ft.thi = inv ? R->d_thii : R->d_thi;
        }
      if (c6)
        {
          /* long columns in two passes (k_ntt_c6) */
          ft.tlo = inv ? R->d_tloi : R->d_tlo;
          ft.thi = inv ? R->d_thii : R->d_thi;
          ft.rr = R->d_rr;
          ntt_fuse fa = ft, fb = ft;
          fb.sc = NULL;
          if (!inv)
            {
              fa.zon = fx.zon;
              fa.nz = fx.nz;
              fa.one_at = fx.one_at;
              fa.sc = NULL;
              ntt_c6_pass (R, res, rowlen, rows, split, r1lg, 0, 0, fa);
              ntt_c6_pass (R, res, rowlen, rows, split, r1lg, 1, 0, fb);
              if (!cols_only)
                ntt_sub (R, res, rowlen, rows, split, R1, R2, 1, 0, fr,
                         tw ? R->d_wsr[tw] : NULL);                 /* rows */
            }
          else
            {
              if (!cols_only)
                ntt_sub (R, res, rowlen, rows, split, R1, R2, 1, 1, fx,
                         tw ? R->d_wsir[tw] : NULL);
              ntt_c6_pass (R, res, rowlen, rows, split, r1lg, 1, 1, fb);
              ntt_c6_pass (R, res, rowlen, rows, split, r1lg, 0, 1, fa);
            }
        }
      else if (!inv)
        {
          ntt_fuse fc = ft;
          fc.zon = fx.zon;
          fc.nz = fx.nz;
          fc.one_at = fx.one_at;
          ntt_cols (R, res, rowlen, rows, r1lg, R2, 0, fc);       /* columns */
          if (!cols_only && !ftw)
            {
              k_twiddle<<<dim3 (gx (len), gy (rows)), 256>>> (
                  res, rowlen, rows, R->P, lg, r1lg, base, R->K, R->d_p,
                  R->d_tlo, R->d_thi, tw);
              CUDA_CHECK (cudaGetLastError ());
            }
          if (!cols_only)
            ntt_sub (R, res, rowlen, rows, split, R1, R2, 1, 0, fr,
                     tw ? R->d_wsr[tw] : NULL);                     /* rows */
        }
      else
        {
          if (!cols_only)
            ntt_sub (R, res, rowlen, rows, split, R1, R2, 1, 1, fx,
                     tw ? R->d_wsir[tw] : NULL);
          if (!cols_only && !ftw)
            {
              k_twiddle<<<dim3 (gx (len), gy (rows)), 256>>> (
                  res, rowlen, rows, R->P, lg, r1lg, base, R->K, R->d_p,
                  R->d_tloi, R->d_thii, tw);
              CUDA_CHECK (cudaGetLastError ());
            }
          ntt_cols (R, res, rowlen, rows, r1lg, R2, 1, ft);
        }
    }
  if (inv && fs.sc == NULL)
    {
      k_scale<<<flat_blocks ((size_t) rows << lg), 256>>> (
          res, rowlen, rows, R->P, lg, R->KV, nmul, R->d_p, sct);
      CUDA_CHECK (cudaGetLastError ());
    }
  rp_end (RP_NTT);
}

void
gpu_rns_ntt (gpu_rns *R, uint32_t *res, size_t rowlen, int rows, int lg,
             int inv, int nmul)
{
  ntt_ex (R, res, rowlen, rows, lg, inv, nmul, NULL);
}

/* the four-step rows' length 2^split of ntt_ex for length 2^lg (lg >
   base): rows of 2^13 with the twiddle in the column pass if the columns
   are short enough, else rows of 2^base */
static int
ntt_split (const gpu_rns *R, int lg)
{
  const bool fuse = getenv ("GMPECM_RNS_RADIX2") == NULL;
  const int c6 = ntt_c6 (R, lg);
  return c6 ? c6 : fuse && lg - std::min (R->base, 13) <= 7
                   ? std::min (R->base, 13) : R->base;
}

static void
rns_mul (gpu_rns *R, uint32_t *r, const uint32_t *a, const uint32_t *b,
         size_t rowlen, int rows, size_t len, int share)
{
  int lg = 0;
  while (((size_t) 1 << lg) < len)
    lg++;
  assert (((size_t) 1 << lg) == len);
  rns_prof.lg = lg;
  rp_begin ();
  if (lg > R->K)
    {
      /* twisted transforms: their own product */
      const int tw = lg - R->K;
      const unsigned nb = flat_blocks ((size_t) rows << R->K);
#define MUL_TW(T) \
  case T:                                                                    \
    k_mul_tw<T><<<nb, 256>>> (r, a, b, rowlen, rows, R->P, lg, share,       \
                              R->d_p, R->d_pinv, tw_make (R, lg));           \
    break
      switch (tw)
        {
        MUL_TW (1); MUL_TW (2); MUL_TW (3); MUL_TW (4);
        default: assert (0);
        }
#undef MUL_TW
    }
  else
  k_mul<<<flat_blocks ((size_t) rows << lg), 256>>> (r, a, b, rowlen, rows,
                                                     R->P, lg, share, R->d_p,
                                                     R->d_pinv);
  CUDA_CHECK (cudaGetLastError ());
  rp_end (RP_MUL);
}

void
gpu_rns_mul (gpu_rns *R, uint32_t *r, const uint32_t *a, const uint32_t *b,
             size_t rowlen, int rows, size_t len, int bbc)
{
  rns_mul (R, r, a, b, rowlen, rows, len, bbc ? rows / R->P : 1);
}

void
gpu_rns_muladd (gpu_rns *R, uint32_t *r, const uint32_t *a,
                const uint32_t *b, size_t rowlen, int rows, size_t len)
{
  int lg = 0;
  while (((size_t) 1 << lg) < len)
    lg++;
  /* a plain pointwise product: not for twisted lengths */
  assert (((size_t) 1 << lg) == len && lg <= R->K);
  rns_prof.lg = lg;
  rp_begin ();
  k_muladd<<<flat_blocks ((size_t) rows << lg), 256>>> (r, a, b, rowlen, rows,
                                                        R->P, lg, R->d_p,
                                                        R->d_pinv);
  CUDA_CHECK (cudaGetLastError ());
  rp_end (RP_MUL);
}

static uint32_t *
scratch (gpu_rns *R, size_t words)
{
  if (R->tmp_words < words)
    {
      if (R->d_tmp != NULL)
        CUDA_CHECK (cudaFree (R->d_tmp));
      /* no scratch until the new one is there (rns_malloc may throw) */
      R->d_tmp = NULL;
      R->tmp_words = 0;
      rns_malloc ((void **) &R->d_tmp, words * sizeof (uint32_t), __LINE__);
      R->tmp_words = words;
    }
  return R->d_tmp;
}

/* in-block lengths done by k_conv_fused */
static bool
cf_ok (const gpu_rns *R, int lg)
{
  static int off = -1;
  if (off < 0)
    off = getenv ("GMPECM_RNS_NOFUSE") != NULL
          || getenv ("GMPECM_RNS_RADIX2") != NULL;
  return !off && lg >= 6 && lg <= std::min (R->base, 13);
}

static void
conv_fused (gpu_rns *R, int mode, int lg, int rows, cf_args g)
{
  const int m = 1 << lg;
  static int nv16 = -1;
  if (nv16 < 0)
    nv16 = getenv ("GMPECM_RNS_CF8") == NULL;
  const int nv = lg >= 13 && nv16 ? 16 : 8;
  const int th = m / nv;
  const int rpb = th >= 128 ? 1 : 128 / th;
  const size_t smem = (size_t) m * 4 * rpb;
  assert (smem <= 48 * 1024);
  g.sc = R->d_sct;
  g.K = R->KV;                      /* g.K: SC's rows of K + 1 */
  if (g.segs == 0)
    {
      g.segs = 1;
      g.orl = m;
    }
  if (g.yrl == 0)
    g.yrl = g.orl;
  rows *= g.segs;
  dim3 grid (1, gy ((rows + rpb - 1) / rpb));
  rns_prof.lg = lg;
  rp_begin ();
#define CF(MODE) \
  case MODE:                                                                 \
    if (nv == 16)                                                            \
      k_conv_fused<MODE, 16><<<grid, dim3 (th, rpb), smem>>> (               \
        rows, R->P, lg, R->base, R->d_p, R->d_pinv, R->d_ws, R->d_wsi, g);   \
    else                                                                     \
      k_conv_fused<MODE, 8><<<grid, dim3 (th, rpb), smem>>> (                \
        rows, R->P, lg, R->base, R->d_p, R->d_pinv, R->d_ws, R->d_wsi, g);   \
    break
  switch (mode)
    {
    CF (CF_PREP); CF (CF_TWO); CF (CF_PRE); CF (CF_CORR);
    }
#undef CF
  CUDA_CHECK (cudaGetLastError ());
  rp_end (RP_NTT);
}

/* from_z of NA coefficients into rows of length 2^LG and their forward
   transforms, the zero entries not written but known to the transform's
   first pass (ONE_AT: a 1 there) */
static void
from_z_fwd (gpu_rns *R, uint32_t *X, const uint32_t *a, size_t sa,
            size_t na, int batch, int lg, size_t one_at)
{
  const size_t len = (size_t) 1 << lg;
  if (ntt_first_ok () && lg >= 1)   /* length 1: no pass to fold into */
    {
      from_z (R, X, len, a, sa, na, batch, ~(size_t) 0, false);
      ntt_fuse f = ntt_fuse ();
      f.zon = 1;
      f.nz = na;
      f.one_at = one_at;
      ntt_ex (R, X, len, batch * R->P, lg, 0, 0, &f);
    }
  else
    {
      from_z (R, X, len, a, sa, na, batch, one_at);
      gpu_rns_ntt (R, X, len, batch * R->P, lg, 0, 0);
    }
}

/* RES <- the inverse transform of SRC (or RES, if NULL) times MULB
   (polynomial j of SRC times j / SHARE of MULB), NMUL = 1 */
static void
mul_inv (gpu_rns *R, uint32_t *res, const uint32_t *src, const uint32_t *mulb,
         int share, int rows, int lg)
{
  const size_t len = (size_t) 1 << lg;
  if (ntt_first_ok () && lg >= 1)   /* length 1: no pass to fold into */
    {
      ntt_fuse f = ntt_fuse ();
      f.src = src;
      f.mulb = mulb;
      f.mshare = share;
      ntt_ex (R, res, len, rows, lg, 1, 1, &f, false, R->d_sct);
    }
  else
    {
      rns_mul (R, res, src != NULL ? src : res, mulb, len, rows, len, share);
      ntt_ex (R, res, len, rows, lg, 1, 1, NULL, false, R->d_sct);
    }
}

/* four-step lengths whose rows pass (2^13) k_conv_fused does: the
   forward column passes apart (seg_fwd), then the rows passes, product and
   inverse rows passes fused, then the inverse column pass (seg_conv).
   Opt-in (GMPECM_RNS_SEG): on an RTX 3070 it saves the traffic of two row
   passes but is no faster (c200, B1 = 110e6: 2164 vs 2158 ms), the fused
   kernel at 2^13 holding fewer threads per SM than k_ntt_rad. */
static bool
seg_ok (const gpu_rns *R, int lg)
{
  static int on = -1;
  if (on < 0)
    on = getenv ("GMPECM_RNS_SEG") != NULL;
  return on && cf_ok (R, 13) && ntt_first_ok () && R->base >= 13
         && lg > R->base && lg - 13 <= 7 && lg <= R->K;
}

static void
seg_fwd (gpu_rns *R, uint32_t *X, const uint32_t *a, size_t sa, size_t na,
         int batch, int lg, size_t one_at)
{
  const size_t len = (size_t) 1 << lg;
  from_z (R, X, len, a, sa, na, batch, ~(size_t) 0, false);
  ntt_fuse f = ntt_fuse ();
  f.zon = 1;
  f.nz = na;
  f.one_at = one_at;
  ntt_ex (R, X, len, batch * R->P, lg, 0, 0, &f, true);
}

static void
seg_conv (gpu_rns *R, int mode, int lg, int rows, cf_args g)
{
  const size_t len = (size_t) 1 << lg;
  g.segs = (int) (len >> 13);
  g.orl = len;
  g.noscale = 1;
  g.nx = g.ny = 1 << 13;
  if (g.xrl == 0)
    g.xrl = len;
  if (g.yrl == 0)
    g.yrl = len;
  conv_fused (R, mode, 13, rows, g);
  ntt_ex (R, g.out, len, rows, lg, 1, 1, NULL, true, R->d_sct);
}

void
gpu_rns_prep (gpu_rns *R, uint32_t *out, const uint32_t *b, size_t sb,
              size_t nb, int lg, int batch)
{
  const size_t len = (size_t) 1 << lg;
  if (cf_ok (R, lg))
    {
      from_z (R, out, len, b, sb, nb, batch, ~(size_t) 0, false);
      cf_args g = cf_args ();
      g.out = out;
      g.x = out;
      g.xrl = len;
      g.nx = (int) nb;
      conv_fused (R, CF_PREP, lg, batch * R->P, g);
      return;
    }
  from_z_fwd (R, out, b, sb, nb, batch, lg, ~(size_t) 0);
}

int
gpu_rns_conv_prep (gpu_rns *R, uint32_t *c, size_t sc, size_t o0, size_t oc,
                   const uint32_t *a, size_t sa, size_t na,
                   const uint32_t *bprep, int share, int lg, int batch,
                   const gpu_rns_add *add)
{
  assert (lg <= R->KV && share >= 1);
  const size_t len = (size_t) 1 << lg;
  assert (na <= len && o0 + oc <= len);
  const int rows = batch * R->P;
  uint32_t *X = scratch (R, (size_t) rows * len);
  if (cf_ok (R, lg))
    {
      from_z (R, X, len, a, sa, na, batch, ~(size_t) 0, false);
      cf_args g = cf_args ();
      g.out = X;
      g.x = X;
      g.xrl = len;
      g.nx = (int) na;
      g.y = bprep;
      g.share = share;
      conv_fused (R, CF_PRE, lg, rows, g);
      return to_z_t (R, c, sc, X + o0, len, oc, batch, 0, add);
    }
  if (seg_ok (R, lg))
    {
      seg_fwd (R, X, a, sa, na, batch, lg, ~(size_t) 0);
      cf_args g = cf_args ();
      g.out = X;
      g.x = X;
      g.y = bprep;
      g.share = share;
      seg_conv (R, CF_PRE, lg, rows, g);
      return to_z_t (R, c, sc, X + o0, len, oc, batch, 0, add);
    }
  from_z_fwd (R, X, a, sa, na, batch, lg, ~(size_t) 0);
  mul_inv (R, X, NULL, bprep, share, rows, lg);
  return to_z_t (R, c, sc, X + o0, len, oc, batch, 0, add);
}

void
gpu_rns_conv (gpu_rns *R, uint32_t *c, size_t sc, size_t o0, size_t oc,
              const uint32_t *a, size_t sa, size_t na, const uint32_t *b,
              size_t sb, size_t nb, const uint32_t *bprep, int lg, int batch)
{
  assert (lg <= R->KV);
  const size_t len = (size_t) 1 << lg;
  if (bprep != NULL)
    {
      gpu_rns_conv_prep (R, c, sc, o0, oc, a, sa, na, bprep,
                         sb == 0 ? batch : 1, lg, batch);
      return;
    }
  assert (na <= len && nb <= len && o0 + oc <= len);
  const int rows = batch * R->P;
  const int brows = sb == 0 ? R->P : rows;
  uint32_t *X = scratch (R, (size_t) (rows + brows) * len);
  uint32_t *Y = X + (size_t) rows * len;
  if (cf_ok (R, lg))
    {
      from_z (R, X, len, a, sa, na, batch, ~(size_t) 0, false);
      cf_args g = cf_args ();
      g.out = X;
      g.x = X;
      g.xrl = len;
      g.nx = (int) na;
      if (brows != rows)
        {
          /* one B for all: its transform once */
          gpu_rns_prep (R, Y, b, sb, nb, lg, 1);
          g.y = Y;
          g.share = batch;
          conv_fused (R, CF_PRE, lg, rows, g);
        }
      else
        {
          from_z (R, Y, len, b, sb, nb, batch, ~(size_t) 0, false);
          g.y = Y;
          g.yrl = len;
          g.ny = (int) nb;
          conv_fused (R, CF_TWO, lg, rows, g);
        }
      to_z_t (R, c, sc, X + o0, len, oc, batch);
      return;
    }
  if (seg_ok (R, lg) && brows == rows)
    {
      seg_fwd (R, X, a, sa, na, batch, lg, ~(size_t) 0);
      seg_fwd (R, Y, b, sb, nb, batch, lg, ~(size_t) 0);
      cf_args g = cf_args ();
      g.out = X;
      g.x = X;
      g.y = Y;
      seg_conv (R, CF_TWO, lg, rows, g);
      to_z_t (R, c, sc, X + o0, len, oc, batch);
      return;
    }
  from_z_fwd (R, X, a, sa, na, batch, lg, ~(size_t) 0);
  from_z_fwd (R, Y, b, sb, nb, brows / R->P, lg, ~(size_t) 0);
  mul_inv (R, X, NULL, Y, brows != rows ? batch : 1, rows, lg);
  to_z_t (R, c, sc, X + o0, len, oc, batch);
}

void
gpu_rns_conv_monic (gpu_rns *R, uint32_t *c, size_t sc, const uint32_t *a,
                    size_t sa, const uint32_t *b, size_t sb, size_t d,
                    int batch, uint32_t *keepx, uint32_t *keepy)
{
  int lg = 0;
  while (((size_t) 1 << lg) < 2 * d)
    lg++;
  assert (((size_t) 1 << lg) == 2 * d && lg <= R->KV);
  const size_t len = 2 * d;
  const int rows = batch * R->P;
  if (cf_ok (R, lg))
    {
      /* row j: A's residues in entries 0 .. d-1, B's in d .. 2d-1, then
         the product in place */
      uint32_t *W = scratch (R, (size_t) rows * len);
      from_z (R, W, len, a, sa, d, batch, ~(size_t) 0, false);
      from_z (R, W + d, len, b, sb, d, batch, ~(size_t) 0, false);
      cf_args g = cf_args ();
      g.out = W;
      g.x = W;
      g.y = W + d;
      g.xrl = g.yrl = len;
      g.nx = g.ny = (int) d;
      g.monic = 1;
      g.kx = keepx;
      g.ky = keepy;
      conv_fused (R, CF_TWO, lg, rows, g);
      to_z_t (R, c, sc, W, len, len, batch, 1);
      return;
    }
  uint32_t *Z = scratch (R, (size_t) (keepx ? 1 : 2) * rows * len);
  uint32_t *X = keepx ? keepx : Z, *Y = keepx ? keepy : Z + (size_t) rows * len;
  /* x^d + A and x^d + B: their cyclic product of length 2d has the x^2d
     term at x^0 */
  if (seg_ok (R, lg))
    {
      seg_fwd (R, X, a, sa, d, batch, lg, d);
      seg_fwd (R, Y, b, sb, d, batch, lg, d);
      cf_args g = cf_args ();
      g.out = Z;
      g.x = X;
      g.y = Y;
      g.kx = keepx;
      g.ky = keepy;
      seg_conv (R, CF_TWO, lg, rows, g);
      to_z_t (R, c, sc, Z, len, len, batch, 1);
      return;
    }
  from_z_fwd (R, X, a, sa, d, batch, lg, d);
  from_z_fwd (R, Y, b, sb, d, batch, lg, d);
  mul_inv (R, Z, Z == X ? NULL : X, Y, 1, rows, lg);
  to_z_t (R, c, sc, Z, len, len, batch, 1);
}

/* For transforms of length 2^LG: entry e of the result is the position of
   frequency -f, f the frequency at e, plus 2^31 if (-1)^f = -1.  Found
   once per length from the transform of the polynomial x, whatever order
   the transform leaves (entry e holds w^f): with g = w^u, u odd, one of
   the values of order 2^LG, the entry holding g^k has the frequency u k,
   so the entries of g^k and g^-k are each other's, and the parity of k is
   that of the frequency.  First tried: the order the transforms are
   built to leave (bit-reversed in a block; four-step: frequency k1 + R1 k2
   at row bitrev (k1), column bitrev (k2)), checked against every entry
   with one table of the powers of w.  The order depends only on the
   transform's shape, so the maps are kept (on the host) for later
   contexts. */
static const uint32_t *
negmap (gpu_rns *R, int lg)
{
  assert (lg <= R->K);
  if ((int) R->d_negmap.size () <= lg)
    R->d_negmap.resize (lg + 1, NULL);
  if (R->d_negmap[lg] != NULL)
    return R->d_negmap[lg];
  static std::map<std::vector<uint32_t>, std::vector<uint32_t> > cache;
  const std::vector<uint32_t> key = { R->p[0], (uint32_t) R->K,
                                      (uint32_t) R->base,
                                      (uint32_t) R->split,
                                      (uint32_t) R->ncol, (uint32_t) lg };
  auto c = cache.find (key);
  if (c == cache.end ())
    {
      const size_t len = (size_t) 1 << lg;
      std::vector<uint32_t> h (len, 0);
      if (len > 1)
        h[1] = 1;
      uint32_t *d;
      CUDA_CHECK (cudaMalloc ((void **) &d, (size_t) R->P * len * 4));
      CUDA_CHECK (cudaMemset (d, 0, (size_t) R->P * len * 4));
      CUDA_CHECK (cudaMemcpy (d, h.data (), len * 4, cudaMemcpyHostToDevice));
      gpu_rns_ntt (R, d, len, R->P, lg, 0, 0);
      CUDA_CHECK (cudaMemcpy (h.data (), d, len * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK (cudaFree (d));
      const uint64_t p = R->p[0];
      std::vector<uint32_t> map (len);
      {
        /* the designed order: f (e), and its inverse */
        const int base = R->base;
        const int sl = lg <= base ? lg : ntt_split (R, lg);
        const int r1 = lg - sl;
        auto brev = [] (uint32_t v, int bits) -> uint32_t
          {
            uint32_t r = 0;
            for (int t = 0; t < bits; t++, v >>= 1)
              r = (r << 1) | (v & 1);
            return r;
          };
        auto f = [&] (uint32_t e) -> uint32_t
          {
            return brev (e >> sl, r1) + (brev (e & ((1u << sl) - 1), sl) << r1);
          };
        auto finv = [&] (uint32_t k) -> uint32_t
          {
            return (brev (k & ((1u << r1) - 1), r1) << sl) + brev (k >> r1, sl);
          };
        bool good = len >= 2;
        if (good)
          {
            const uint64_t w = h[finv (1)] % p;
            std::vector<uint32_t> pw (len);
            uint64_t x = 1;
            for (size_t k = 0; k < len; k++, x = x * w % p)
              pw[k] = (uint32_t) x;
            for (size_t e = 0; e < len && good; e++)
              good = finv (f ((uint32_t) e)) == e && h[e] % p == pw[f ((uint32_t) e)];
          }
        if (good)
          {
            for (size_t e = 0; e < len; e++)
              {
                const uint32_t k = f ((uint32_t) e);
                map[e] = finv ((uint32_t) ((len - k) & (len - 1)))
                         | ((k & 1) ? 0x80000000u : 0);
              }
            c = cache.insert (std::make_pair (key, map)).first;
            R->d_negmap[lg] = upload (R, c->second);
            return R->d_negmap[lg];
          }
      }
      std::vector<std::pair<uint32_t, uint32_t> > pos (len);
      for (size_t e = 0; e < len; e++)
        pos[e] = std::make_pair ((uint32_t) (h[e] % p), (uint32_t) e);
      std::sort (pos.begin (), pos.end ());
      /* a value of order len (half of them are) */
      uint64_t g = 1;
      for (size_t e = 0; e < len; e++)
        {
          g = h[e] % p;
          if (len == 1 || powmod64 (g, len / 2, p) != 1)
            break;
        }
      /* at[k]: the entry holding g^k */
      std::vector<uint32_t> at (len);
      uint64_t x = 1;
      for (size_t k = 0; k < len; k++)
        {
          auto it = std::lower_bound (pos.begin (), pos.end (),
                                      std::make_pair ((uint32_t) x,
                                                      (uint32_t) 0));
          assert (it != pos.end () && it->first == x);
          at[k] = it->second;
          x = x * g % p;
        }
      for (size_t k = 0; k < len; k++)
        map[at[k]] = at[(len - k) & (len - 1)] | ((k & 1) ? 0x80000000u : 0);
      c = cache.insert (std::make_pair (key, map)).first;
    }
  R->d_negmap[lg] = upload (R, c->second);
  return R->d_negmap[lg];
}

/* r (2 NODES P rows) = B's transforms times the children's at -f, less the
   x^d term ((-1)^f): item 2j the right child (KY), 2j + 1 the left (KX) */
__global__ void
k_mul_corr (uint32_t *r, const uint32_t *bp, const uint32_t *kx,
            const uint32_t *ky, int lg, int P, size_t nodes,
            const uint32_t *map, const uint32_t *pr, const uint32_t *pinv)
{
  const size_t len = (size_t) 1 << lg, total = 2 * nodes * P << lg;
  for (size_t x = (size_t) blockIdx.x * blockDim.x + threadIdx.x; x < total;
       x += (size_t) gridDim.x * blockDim.x)
    {
      const size_t row = x >> lg, e = x & (len - 1);
      const size_t item = row / P, q = row % P, src = (item >> 1) * P + q;
      const uint32_t m = map[e], p = pr[q], p2 = 2 * p;
      const uint32_t *k = (item & 1) ? kx : ky;
      /* the child alone: x^d + a at -f, less (-1)^f */
      uint32_t c = k[src * len + (m & 0x7fffffffu)] + p2
                   - ((m >> 31) ? p - 1 : 1);
      c = rns_red (c, p2);
      r[x] = rns_mont (bp[src * len + e], c, p, pinv[q]);
    }
}

int
gpu_rns_corr_kept (gpu_rns *R, uint32_t *c, size_t sc, size_t oc,
                   const uint32_t *bprep, const uint32_t *keepx,
                   const uint32_t *keepy, size_t d, int nodes,
                   const gpu_rns_add *add)
{
  int lg = 0;
  while (((size_t) 1 << lg) < 2 * d)
    lg++;
  /* not for twisted lengths (no negmap: gpu_rns_native_lg) */
  assert (((size_t) 1 << lg) == 2 * d && lg <= R->K && oc <= d);
  const size_t len = 2 * d;
  const int rows = 2 * nodes * R->P;
  const uint32_t *map = negmap (R, lg);
  uint32_t *X = scratch (R, (size_t) rows * len);
  if (cf_ok (R, lg))
    {
      cf_args g = cf_args ();
      g.out = X;
      g.x = keepx;
      g.y = keepy;
      g.kx = (uint32_t *) bprep;
      g.map = map;
      conv_fused (R, CF_CORR, lg, rows, g);
      return to_z_t (R, c, sc, X, len, oc, 2 * nodes, 0, add);
    }
  if (seg_ok (R, lg))
    {
      cf_args g = cf_args ();
      g.out = X;
      g.x = keepx;
      g.y = keepy;
      g.kx = (uint32_t *) bprep;
      g.map = map;
      seg_conv (R, CF_CORR, lg, rows, g);
      return to_z_t (R, c, sc, X, len, oc, 2 * nodes, 0, add);
    }
  rns_prof.lg = lg;
  rp_begin ();
  k_mul_corr<<<flat_blocks ((size_t) rows << lg), 256>>> (
      X, bprep, keepx, keepy, lg, R->P, (size_t) nodes, map, R->d_p,
      R->d_pinv);
  CUDA_CHECK (cudaGetLastError ());
  rp_end (RP_MUL);
  ntt_ex (R, X, len, rows, lg, 1, 1, NULL, false, R->d_sct);
  return to_z_t (R, c, sc, X, len, oc, 2 * nodes, 0, add);
}

void
gpu_rns_reserve (gpu_rns *R, size_t words)
{
  scratch (R, words);
}

void
gpu_rns_polymul (gpu_rns *R, uint32_t *c, const uint32_t *a, size_t na,
                 const uint32_t *b, size_t nb, int batch)
{
  const size_t nc = na + nb - 1;
  int lg = 0;
  while (((size_t) 1 << lg) < nc)
    lg++;
  gpu_rns_conv (R, c, nc, 0, nc, a, na, na, b, nb, nb, NULL, lg, batch);
}
