/* gpu_eds.cu: EDS-BGS stage 2 (eds2.c) on the GPU.  See gpu_eds.h and
   gpu_dev/eds_plan.md ("Design").

Copyright 2026 Greg Childers

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 3 of the License, or (at your
option) any later version.

This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
more details.

You should have received a copy of the GNU General Public License
along with this program; see the file COPYING.  If not, see
http://www.gnu.org/licenses/ or write to the Free Software Foundation, Inc.,
51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA.
*/

/* All curves share N and the control flow of eds2.c (D, windows, lengths,
 * indices), so every kernel runs the same products on every curve:
 * - numbers are TPI x L limbs (n = TPI L, 16N <= 2^(32n)), lazy Montgomery
 *   form below 2N (gpu_mont.cuh), R = 2^(32n);
 * - a vector of C curves is curve-major: number i of curve c at (c SC + i SE)
 *   numbers from its first, an "operand" (ed_opd);
 * - instances whose loops depend on data that differs between instances
 *   (psi_single's bits) are laid out so that a warp shares that data;
 * - divisions go through one batched inversion (product tree over all
 *   curves and elements, one mpz_invert on the host, as rt_finish in
 *   gpu_roots.cu).  An element that is not invertible marks its curve dead:
 *   its values are meaningless from then on (the caller reruns it with
 *   eds2.c), and its elements are replaced by 1 in later inversions. */

#include "gpu_eds.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <map>
#include <unordered_set>
#include <algorithm>
#include <chrono>

#include <cuda.h>
#include "cudacommon.h"
#include "gpu_common.cuh"
#include "gpu_mont.cuh"
#include "gpu_rns.h"

/* kernels for L up to this */
#ifndef GPU_EDS_MAX_L
#define GPU_EDS_MAX_L 12
#endif

/* per-curve constants */
enum { EC_X, EC_Y, EC_A, EC_B, EC_P2, EC_P3, EC_P4, EC_P5, EC_IP2,
       EC_COUNT };

/* modes of ed_vop_kernel */
enum { VO_COPY, VO_MUL, VO_SQR, VO_SET1, VO_NEG };

/* modes of ed_tree_kernel */
enum { TR_UP, TR_DOWN };

struct ed_cst {
  const uint32_t *N;     /* N, n limbs */
  const uint32_t *one;   /* R mod N */
  uint32_t np0, n;
};

/* number index c SC + i SE from P */
struct ed_opd {
  uint32_t *p;
  uint64_t sc, se;
  uint64_t lc, ch;       /* lc != 0: element i is at (i % lc) ch + i / lc
                            (chains interleaved, see ed_rec_kernel) */
  uint64_t rl;           /* rl != 0: element i is at rl - 1 - i */
};

/* number index of element I of curve C */
__host__ __device__ __forceinline__ uint64_t
ed_ix (const ed_opd &o, uint64_t c, uint64_t i)
{
  if (o.lc != 0)
    i = (i % o.lc) * o.ch + i / o.lc;
  if (o.rl != 0)
    i = o.rl - 1 - i;
  return c * o.sc + i * o.se;
}

/* ---- device helpers ---------------------------------------------------- */

template<int L>
GM_DEV void
ed_ld (uint32_t (&x)[L], const uint32_t * __restrict__ buf, uint64_t i,
       uint32_t n, uint32_t off)
{
  const uint32_t *p = buf + i * n + off;
#pragma unroll
  for (int k = 0; k < L; k++)
    x[k] = p[k];
}

template<int L>
GM_DEV void
ed_st (uint32_t * __restrict__ buf, const uint32_t (&x)[L], uint64_t i,
       uint32_t n, uint32_t off)
{
  uint32_t *p = buf + i * n + off;
#pragma unroll
  for (int k = 0; k < L; k++)
    p[k] = x[k];
}

template<int L>
GM_DEV void
ed_cp (uint32_t (&r)[L], const uint32_t (&a)[L])
{
#pragma unroll
  for (int k = 0; k < L; k++)
    r[k] = a[k];
}

template<int L>
GM_DEV void
ed_zero (uint32_t (&r)[L])
{
#pragma unroll
  for (int k = 0; k < L; k++)
    r[k] = 0;
}

/* arithmetic mod N for one group (inputs and outputs below 2N) */
template<int L, class G, bool SOLO>
struct ed_ar {
  const G &g;
  uint32_t N[L], N2[L], np0;
  GM_DEV ed_ar (const G &gg, const ed_cst &c, uint32_t off) : g (gg)
  {
#pragma unroll
    for (int k = 0; k < L; k++)
      N[k] = c.N[off + k];
    gm_dbl<L, SOLO> (g, N2, N);
    np0 = c.np0;
  }
  GM_DEV void mul (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L])
  {
    gm_mul<L, SOLO> (g, r, a, b, N, np0);
  }
  GM_DEV void sqr (uint32_t (&r)[L], const uint32_t (&a)[L])
  {
    gm_sqr<L, SOLO> (g, r, a, N, np0);
  }
  GM_DEV void add (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L])
  {
    gm_add<L, SOLO> (g, r, a, b);
    gm_sub<L, SOLO> (g, r, r, N2, N2);
  }
  GM_DEV void sub (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L])
  {
    gm_sub<L, SOLO> (g, r, a, b, N2);
  }
  GM_DEV void neg (uint32_t (&r)[L], const uint32_t (&a)[L])
  {
    uint32_t z[L];
    ed_zero<L> (z);
    gm_sub<L, SOLO> (g, r, z, a, N2);
  }
  /* r = k a, k >= 1 a constant */
  GM_DEV void muls (uint32_t (&r)[L], const uint32_t (&a)[L], uint32_t k)
  {
    uint32_t t[L];
    ed_cp<L> (t, a);
    int top = 31 - __clz (k);
    for (int b = top - 1; b >= 0; b--)
      {
        add (t, t, t);
        if ((k >> b) & 1)
          add (t, t, a);
      }
    ed_cp<L> (r, t);
  }
};

#define ED_INST(g) (((uint64_t) blockIdx.x * blockDim.x + threadIdx.x) \
                    / (g).tpi)

/* ---- kernels ----------------------------------------------------------- */

/* b, psi_2 .. psi_5 of C curves from x, y, a (eds_curve_setup) */
template<int L, bool SOLO>
__global__ void
ed_setup_kernel (uint32_t tpi, uint64_t count, ed_cst c,
                 uint32_t * __restrict__ cv)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g);
  const bool live = inst < count;
  const uint64_t i = live ? inst : count - 1;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group, SOLO> m (g, c, off);
  const uint64_t o = i * EC_COUNT;
  uint32_t x[L], y[L], a[L], b[L], x2[L], x3[L], x4[L], x6[L], t[L], u[L];
  uint32_t p2[L], p3[L];
  ed_ld<L> (x, cv, o + EC_X, n, off);
  ed_ld<L> (y, cv, o + EC_Y, n, off);
  ed_ld<L> (a, cv, o + EC_A, n, off);
  m.sqr (x2, x);
  m.mul (x3, x2, x);
  m.sqr (x4, x2);
  m.sqr (x6, x3);
  /* b = y^2 - x^3 - a x */
  m.sqr (b, y);
  m.sub (b, b, x3);
  m.mul (t, a, x);
  m.sub (b, b, t);
  /* psi_2 = 2y */
  m.add (p2, y, y);
  /* psi_3 = 3x^4 + 6ax^2 + 12bx - a^2 */
  m.muls (p3, x4, 3);
  m.mul (t, a, x2);
  m.muls (t, t, 6);
  m.add (p3, p3, t);
  m.mul (t, b, x);
  m.muls (t, t, 12);
  m.add (p3, p3, t);
  m.sqr (t, a);
  m.sub (p3, p3, t);
  /* psi_4 = 4y (x^6 + 5ax^4 + 20bx^3 - 5a^2x^2 - 4abx - 8b^2 - a^3) */
  ed_cp<L> (u, x6);
  m.mul (t, a, x4);
  m.muls (t, t, 5);
  m.add (u, u, t);
  m.mul (t, b, x3);
  m.muls (t, t, 20);
  m.add (u, u, t);
  m.sqr (t, a);
  m.mul (t, t, x2);
  m.muls (t, t, 5);
  m.sub (u, u, t);
  m.mul (t, a, b);
  m.mul (t, t, x);
  m.muls (t, t, 4);
  m.sub (u, u, t);
  m.sqr (t, b);
  m.muls (t, t, 8);
  m.sub (u, u, t);
  m.sqr (t, a);
  m.mul (t, t, a);
  m.sub (u, u, t);
  m.mul (u, u, y);
  m.muls (u, u, 4);                    /* psi_4 */
  if (live)
    {
      ed_st<L> (cv, b, o + EC_B, n, off);
      ed_st<L> (cv, p2, o + EC_P2, n, off);
      ed_st<L> (cv, p3, o + EC_P3, n, off);
      ed_st<L> (cv, u, o + EC_P4, n, off);
    }
  /* psi_5 = psi_4 psi_2^3 - psi_3^3 */
  m.sqr (t, p2);
  m.mul (t, t, p2);
  m.mul (t, t, u);
  m.sqr (x2, p3);
  m.mul (x2, x2, p3);
  m.sub (t, t, x2);
  if (live)
    ed_st<L> (cv, t, o + EC_P5, n, off);
}

/* one doubling step of psi_single: blk[i] = psi_{k-3+i} -> nb[j] =
   psi_{2k+BASE+j} (BASE = bit - 3), as eds2.c */
template<int L, class G, bool SOLO, int BASE>
GM_DEV void
ed_lstep (ed_ar<L, G, SOLO> &m, uint32_t (&blk)[8][L], uint32_t (&sq)[8][L],
          uint32_t (&nb)[8][L], const uint32_t (&ip2)[L])
{
  uint32_t t0[L], t1[L];
#pragma unroll
  for (int j = 0; j < 8; j++)
    {
      const int t = BASE + j;
      if ((t & 1) == 0)
        {
          /* psi_2m = psi_m (psi_{m+2} psi_{m-1}^2 - psi_{m-2} psi_{m+1}^2)
             / (2y) */
          const int i = t / 2 + 3;
          m.mul (t0, blk[i + 2], sq[i - 1]);
          m.mul (t1, blk[i - 2], sq[i + 1]);
          m.sub (t0, t0, t1);
          m.mul (t0, t0, blk[i]);
          m.mul (nb[j], t0, ip2);
        }
      else
        {
          /* psi_{2m+1} = psi_{m+2} psi_m^3 - psi_{m-1} psi_{m+1}^3 */
          const int i = (t - 1) / 2 + 3;
          m.mul (t0, blk[i + 2], blk[i]);
          m.mul (t0, t0, sq[i]);
          m.mul (t1, blk[i - 1], blk[i + 1]);
          m.mul (t1, t1, sq[i + 1]);
          m.sub (nb[j], t0, t1);
        }
    }
}

/* OUT (c, j) = psi_{KS[j]} of curve c, for j < NK, c < C.  Instance
   j CP + c (CP: C rounded up to whole warps, so that a warp shares k). */
template<int L, bool SOLO>
__global__ void
ed_psi_kernel (uint32_t tpi, uint64_t C, uint64_t Cp, uint64_t nk,
               const int64_t * __restrict__ ks, ed_cst c,
               const uint32_t * __restrict__ cv, ed_opd out)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g);
  uint64_t j = inst / Cp, ci = inst % Cp;
  const bool live = j < nk && ci < C;
  if (j >= nk)
    j = nk - 1;
  if (ci >= C)
    ci = C - 1;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group, SOLO> m (g, c, off);
  const uint64_t o = ci * EC_COUNT;
  int64_t k = ks[j];
  uint32_t r[L];
  if (k == 0)
    ed_zero<L> (r);
  else
    {
      const bool neg = k < 0;
      const uint64_t un = (uint64_t) (neg ? -k : k);
      uint32_t blk[8][L], sq[8][L], nb[8][L], ip2[L];
      ed_ld<L> (ip2, cv, o + EC_IP2, n, off);
      ed_ld<L> (blk[4], cv, o + EC_P2, n, off);
      ed_ld<L> (blk[5], cv, o + EC_P3, n, off);
      ed_ld<L> (blk[6], cv, o + EC_P4, n, off);
      ed_ld<L> (blk[7], cv, o + EC_P5, n, off);
      ed_ld<L> (blk[3], c.one, 0, n, off);
      ed_zero<L> (blk[2]);
      m.neg (blk[1], blk[3]);
      m.neg (blk[0], blk[4]);
      int top = 63 - __clzll ((long long) un);
      /* not unrolled: CUDA 13.3 unrolled it ~32 times at L = 11 (5.7 M
         lines of PTX, ptxas past 32 GB for sm_120; Kyle Askine, PR #3) */
#pragma unroll 1
      for (int bit = top - 1; bit >= 0; bit--)
        {
          /* only psi_{k-2} .. psi_{k+3} are squared (eds2.c squares all
             8) */
#pragma unroll
          for (int i = 1; i < 7; i++)
            m.sqr (sq[i], blk[i]);
          if ((un >> bit) & 1)
            ed_lstep<L, gm_group, SOLO, -2> (m, blk, sq, nb, ip2);
          else
            ed_lstep<L, gm_group, SOLO, -3> (m, blk, sq, nb, ip2);
#pragma unroll
          for (int i = 0; i < 8; i++)
            ed_cp<L> (blk[i], nb[i]);
        }
      if (neg)
        m.neg (r, blk[3]);
      else
        ed_cp<L> (r, blk[3]);
    }
  if (live)
    ed_st<L> (out.p, r, ed_ix (out, ci, j), n, off);
}

/* Projective recurrence (prog_proj) in CH chains of LC terms per curve.
   Chains are interleaved, so that the instances of a warp (consecutive
   chains) load and store neighbouring numbers: term t of chain h of curve
   c is number c CH LC + t CH + h of NUM (numerators) and DEN
   (denominators); it is term h LC + t of the progression, of LEN terms
   (an ed_opd with lc = LC, ch = CH reads them in order).  Chain h starts
   from the 4 terms ST[(c CH + h) 4 + t] (normalised: denominators 1).
   Places past the end of the progression get 1 / 1.  With A = AB[2c],
   B = AB[2c + 1]:  s_i = (A s_{i-1} s_{i-3} - B s_{i-2}^2) / s_{i-4}. */
template<int L, bool SOLO>
__global__ void
ed_rec_kernel (uint32_t tpi, uint64_t C, uint64_t Ch, uint64_t Lc,
               uint64_t len, ed_cst c, uint32_t * __restrict__ num,
               uint32_t * __restrict__ den, const uint32_t * __restrict__ st,
               const uint32_t * __restrict__ AB)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g), cnt = C * Ch;
  const bool live = inst < cnt;
  const uint64_t ii = live ? inst : cnt - 1;
  const uint64_t ci = ii / Ch, h = ii % Ch, t0i = h * Lc;
  const uint64_t lenc = len - t0i < Lc ? len - t0i : Lc;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group, SOLO> m (g, c, off);
  /* 10 numbers live: the window s_{i-3} .. s_{i-1} (numerators n1..n3,
     denominators d1..d3) and 4 temporaries; s_{i-4}, A and B are read
     from memory when needed (s_{i-4} was stored by this instance) */
  uint32_t n1[L], n2[L], n3[L], d1[L], d2[L], d3[L], t0[L], t2[L], t3[L];
  uint32_t Y[L];
  const uint64_t b0 = ci * Ch * Lc + h;       /* term t at b0 + t Ch */
  ed_ld<L> (d1, c.one, 0, n, off);
  for (int t = 0; t < 4 && (uint64_t) t < Lc; t++)
    {
      ed_ld<L> (t0, st, 4 * ii + t, n, off);
      if ((uint64_t) t >= lenc)
        ed_cp<L> (t0, d1);
      if (live)
        {
          ed_st<L> (num, t0, b0 + t * Ch, n, off);
          ed_st<L> (den, d1, b0 + t * Ch, n, off);
        }
    }
  ed_ld<L> (n1, st, 4 * ii + 1, n, off);
  ed_ld<L> (n2, st, 4 * ii + 2, n, off);
  ed_ld<L> (n3, st, 4 * ii + 3, n, off);
  ed_cp<L> (d2, d1);
  ed_cp<L> (d3, d1);
  for (uint64_t i = 4; i < Lc; i++)
    {
      m.sqr (t3, n2);
      m.mul (Y, d3, d1);
      m.mul (t3, t3, Y);
      m.sqr (t2, d2);
      m.mul (Y, Y, t2);
      m.mul (t0, n3, n1);
      m.mul (t0, t0, t2);
      ed_ld<L> (t2, AB, 2 * ci, n, off);              /* A */
      m.mul (t0, t0, t2);
      ed_ld<L> (t2, AB, 2 * ci + 1, n, off);          /* B */
      m.mul (t3, t3, t2);
      m.sub (t0, t0, t3);
      ed_ld<L> (t3, den, b0 + (i - 4) * Ch, n, off);  /* d_{i-4} */
      m.mul (t0, t0, t3);              /* numerator */
      ed_ld<L> (t3, num, b0 + (i - 4) * Ch, n, off);  /* n_{i-4} */
      m.mul (Y, Y, t3);                /* denominator */
      if (live)
        {
          if (i < lenc)
            {
              ed_st<L> (num, t0, b0 + i * Ch, n, off);
              ed_st<L> (den, Y, b0 + i * Ch, n, off);
            }
          else
            {
              ed_ld<L> (t3, c.one, 0, n, off);
              ed_st<L> (num, t3, b0 + i * Ch, n, off);
              ed_st<L> (den, t3, b0 + i * Ch, n, off);
            }
        }
      ed_cp<L> (n1, n2);
      ed_cp<L> (n2, n3);
      ed_cp<L> (n3, t0);
      ed_cp<L> (d1, d2);
      ed_cp<L> (d2, d3);
      ed_cp<L> (d3, Y);
    }
}

/* elementwise over C curves x LEN elements (COUNT = C LEN), then negated
   at odd (ALT = 1) or even (ALT = 2) I:
   VO_COPY r = a, VO_MUL r = a b, VO_SQR r = a^2, VO_SET1 r = 1,
   VO_NEG r = -a */
template<int L, bool SOLO>
__global__ void
ed_vop_kernel (uint32_t tpi, int mode, uint64_t count, uint64_t len,
               ed_cst c, ed_opd r, ed_opd a, ed_opd b, int alt)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g);
  const bool live = inst < count;
  const uint64_t t = live ? inst : count - 1;
  const uint64_t ci = t / len, i = t % len;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group, SOLO> m (g, c, off);
  uint32_t x[L], y[L];
  if (mode == VO_SET1)
    ed_ld<L> (x, c.one, 0, n, off);
  else
    ed_ld<L> (x, a.p, ed_ix (a, ci, i), n, off);
  if (mode == VO_MUL)
    {
      ed_ld<L> (y, b.p, ed_ix (b, ci, i), n, off);
      m.mul (x, x, y);
    }
  else if (mode == VO_SQR)
    m.sqr (x, x);
  else if (mode == VO_NEG)
    m.neg (x, x);
  /* ALT 1: negate odd I, 2: even I */
  if (alt != 0 && (int) (i & 1) == (alt == 1))
    m.neg (x, x);
  if (live)
    ed_st<L> (r.p, x, ed_ix (r, ci, i), n, off);
}

/* product tree levels (contiguous numbers):
   TR_UP:   OUT[i] = A[2i] A[2i+1] (A[2i] if 2i+1 = NA), i < COUNT;
   TR_DOWN: A holds the inverses of the COUNT parents of the NA numbers of
            B, which are replaced by their inverses. */
template<int L, bool SOLO>
__global__ void
ed_tree_kernel (uint32_t tpi, int mode, uint64_t count,
                const uint32_t * __restrict__ a, uint64_t na,
                uint32_t * __restrict__ b, uint32_t * __restrict__ out,
                ed_cst c)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g);
  const bool live = inst < count;
  const uint64_t i = live ? inst : count - 1;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group, SOLO> m (g, c, off);
  uint32_t x[L], y[L];
  if (mode == TR_UP)
    {
      ed_ld<L> (x, a, 2 * i, n, off);
      if (2 * i + 1 < na)
        ed_ld<L> (y, a, 2 * i + 1, n, off);
      else
        ed_ld<L> (y, c.one, 0, n, off);
      m.mul (x, x, y);
      if (live)
        ed_st<L> (out, x, i, n, off);
    }
  else
    {
      uint32_t p[L];
      ed_ld<L> (p, a, i, n, off);
      ed_ld<L> (x, b, 2 * i, n, off);
      if (2 * i + 1 < na)
        ed_ld<L> (y, b, 2 * i + 1, n, off);
      else
        ed_ld<L> (y, c.one, 0, n, off);
      m.mul (y, p, y);
      m.mul (x, p, x);
      if (live)
        {
          ed_st<L> (b, y, 2 * i, n, off);
          if (2 * i + 1 < na)
            ed_st<L> (b, x, 2 * i + 1, n, off);
        }
    }
}

/* prefix products along each curve: v[i] *= v[i-1], i < LEN */
template<int L, bool SOLO>
__global__ void
ed_prefix_kernel (uint32_t tpi, uint64_t C, uint64_t len, ed_cst c,
                  ed_opd v)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g);
  const bool live = inst < C;
  const uint64_t ci = live ? inst : C - 1;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group, SOLO> m (g, c, off);
  uint32_t acc[L], x[L];
  ed_ld<L> (acc, v.p, ed_ix (v, ci, 0), n, off);
  for (uint64_t i = 1; i < len; i++)
    {
      ed_ld<L> (x, v.p, ed_ix (v, ci, i), n, off);
      m.mul (acc, acc, x);
      if (live)
        ed_st<L> (v.p, acc, ed_ix (v, ci, i), n, off);
    }
}

/* Chunked prefix products along each curve (LEN elements of V, CH chunks
   of LCH):
   mode 0: instance (c, h): prefix product inside chunk h, its total into
           TOT[c CH + h] (1 for an empty chunk);
   mode 1: instance (c, i), i < LEN: V[i] *= TOT[c CH + i / LCH - 1] for
           i >= LCH (TOT then holds the prefix products of the totals). */
template<int L, bool SOLO>
__global__ void
ed_scan_kernel (uint32_t tpi, int mode, uint64_t C, uint64_t Ch,
                uint64_t Lch, uint64_t len, ed_cst c, ed_opd v,
                uint32_t * __restrict__ tot)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g), cnt = mode == 0 ? C * Ch : C * len;
  const bool live = inst < cnt;
  const uint64_t ii = live ? inst : cnt - 1;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group, SOLO> m (g, c, off);
  uint32_t acc[L], x[L];
  if (mode == 0)
    {
      const uint64_t ci = ii / Ch, h = ii % Ch, lo = h * Lch;
      if (lo < len)
        ed_ld<L> (acc, v.p, ed_ix (v, ci, lo), n, off);
      else
        ed_ld<L> (acc, c.one, 0, n, off);
      for (uint64_t k = 1; k < Lch; k++)
        {
          const bool in = lo + k < len;
          if (in)
            ed_ld<L> (x, v.p, ed_ix (v, ci, lo + k), n, off);
          else
            ed_ld<L> (x, c.one, 0, n, off);
          m.mul (acc, acc, x);
          if (live && in)
            ed_st<L> (v.p, acc, ed_ix (v, ci, lo + k), n, off);
        }
      if (live)
        ed_st<L> (tot, acc, ii, n, off);
    }
  else
    {
      /* chunk 0 is already done (no early return: the groups of a warp
         must run the same products) */
      const uint64_t ci = ii / len, i = ii % len, h = i / Lch;
      ed_ld<L> (x, v.p, ed_ix (v, ci, i), n, off);
      if (h > 0)
        ed_ld<L> (acc, tot, ci * Ch + h - 1, n, off);
      else
        ed_ld<L> (acc, c.one, 0, n, off);
      m.mul (x, x, acc);
      if (live && h > 0)
        ed_st<L> (v.p, x, ed_ix (v, ci, i), n, off);
    }
}

/* DST (numbers of DNW words) <- SRC (numbers of SNW words, values below
   2^(32 min (DNW, SNW))): number i of curve c at c DSC + i, c SSC + i,
   for i < CNT, c < C; one thread per word */
__global__ void
ed_pack_kernel (uint32_t * __restrict__ dst, uint32_t dnw, uint64_t dsc,
                const uint32_t * __restrict__ src, uint32_t snw, uint64_t ssc,
                uint64_t cnt, uint64_t C)
{
  const uint64_t t = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= C * cnt * dnw)
    return;
  const uint64_t w = t % dnw, x = t / dnw, i = x % cnt, c = x / cnt;
  dst[(c * dsc + i) * dnw + w] = w < snw ? src[(c * ssc + i) * snw + w] : 0;
}

/* ---- kernel table ------------------------------------------------------ */

struct ed_kset {
  decltype (&ed_setup_kernel<1, false>) setup;
  decltype (&ed_psi_kernel<1, false>) psi;
  decltype (&ed_rec_kernel<1, false>) rec;
  decltype (&ed_vop_kernel<1, false>) vop;
  decltype (&ed_tree_kernel<1, false>) tree;
  decltype (&ed_prefix_kernel<1, false>) prefix;
  decltype (&ed_scan_kernel<1, false>) scan;
};

/* Limbs per thread with kernels: groups of TPI = 2..32 threads (narrow)
   for ED_NL, one thread per curve (solo, the even/odd products of
   gpu_mont.cuh) for the even L of ED_SL.  Development builds can take
   fewer (GPU_EDS_MAX_L, GPU_EDS_SOLO_ONLY). */
#ifndef GPU_EDS_SOLO_MAX_L
#define GPU_EDS_SOLO_MAX_L 24
#endif
static const uint32_t ed_NL[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
static const uint32_t ed_SL[] = { 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24 };

template<int L, bool SOLO>
static void
ed_put (ed_kset *t)
{
  constexpr bool want = SOLO
#ifdef GPU_EDS_SOLO_ONLY
    ? L == GPU_EDS_SOLO_ONLY
#else
    ? L <= GPU_EDS_SOLO_MAX_L
#endif
    : L <= GPU_EDS_MAX_L;
  if constexpr (want)
    {
      t[L].setup = ed_setup_kernel<L, SOLO>;
      t[L].psi = ed_psi_kernel<L, SOLO>;
      t[L].rec = ed_rec_kernel<L, SOLO>;
      t[L].vop = ed_vop_kernel<L, SOLO>;
      t[L].tree = ed_tree_kernel<L, SOLO>;
      t[L].prefix = ed_prefix_kernel<L, SOLO>;
      t[L].scan = ed_scan_kernel<L, SOLO>;
    }
}

static const ed_kset *
ed_kset_for (uint32_t tpi, uint32_t L)
{
  static ed_kset tn[25], ts[25];
  static bool init = false;
  if (!init)
    {
      memset (tn, 0, sizeof (tn));
      memset (ts, 0, sizeof (ts));
      ed_put<1, false> (tn);
      ed_put<2, false> (tn);
      ed_put<3, false> (tn);
      ed_put<4, false> (tn);
      ed_put<5, false> (tn);
      ed_put<6, false> (tn);
      ed_put<8, false> (tn);
      ed_put<7, false> (tn);
      ed_put<9, false> (tn);
      ed_put<10, false> (tn);
      ed_put<11, false> (tn);
      ed_put<12, false> (tn);
      ed_put<4, true> (ts);
      ed_put<6, true> (ts);
      ed_put<8, true> (ts);
      ed_put<10, true> (ts);
      ed_put<12, true> (ts);
      ed_put<14, true> (ts);
      ed_put<16, true> (ts);
      ed_put<18, true> (ts);
      ed_put<20, true> (ts);
      ed_put<22, true> (ts);
      ed_put<24, true> (ts);
      init = true;
    }
  if (L < 1 || L > 24 || tpi > 32 || (tpi & (tpi - 1)) != 0)
    return NULL;
  const ed_kset *k = tpi == 1 ? &ts[L] : &tn[L];
  return k->setup != NULL ? k : NULL;
}

/* Solo if a solo kernel has at most 2 limbs more than NEED (stage 1 picks
   solo at c200 on a T4: 1.4 times faster than 2 x 11); else the fewest
   limbs TPI L >= NEED, then the fewest threads.  GMPECM_EDS_SHAPE=TPI:L
   (development) forces one. */
static bool
ed_shape (uint32_t need, uint32_t *tpi, uint32_t *L)
{
  const char *ev = getenv ("GMPECM_EDS_SHAPE");
  uint32_t ft, fl;
  if (ev != NULL && sscanf (ev, "%u:%u", &ft, &fl) == 2
      && ed_kset_for (ft, fl) != NULL && ft * fl >= need)
    {
      *tpi = ft;
      *L = fl;
      return true;
    }
  for (uint32_t l : ed_SL)
    if (l >= need && l <= need + 2 && ed_kset_for (1, l) != NULL)
      {
        *tpi = 1;
        *L = l;
        return true;
      }
  uint32_t best = 0;
  for (uint32_t t = 2; t <= 32; t *= 2)
    for (uint32_t l : ed_NL)
      if (l * t >= need && ed_kset_for (t, l) != NULL
          && (best == 0 || l * t < best || (l * t == best && t < *tpi)))
        {
          best = l * t;
          *tpi = t;
          *L = l;
        }
  return best != 0;
}

/* ---- host side --------------------------------------------------------- */

/* shortest chain of a progression (4 of its terms come from coarse
   progressions) */
#define ED_LC_MIN 64

struct gpu_eds {
  mpz_t N, R, R2, Rinv;
  uint32_t n, tpi, L, np0;
  uint64_t C;
  int verbose;
  const ed_kset *k;              /* the shape TPI x L */
  /* the kernels of each family, on the same numbers of n limbs: vector
     ops (elementwise, inversion tree, setup), psi_single, recurrences
     (progressions, prefix products) */
  struct { const ed_kset *k; uint32_t tpi; } fv, fp, fr;
  uint32_t *d_N, *d_one, *d_cv;
  uint32_t *d_tree;
  size_t tree_cap;               /* numbers */
  int64_t *d_ks;
  size_t ks_cap;
  std::vector<int> dead;
  std::map<int64_t, uint32_t *> coef;   /* step -> A, B of every curve */
  uint64_t target;               /* instances that fill the GPU */
  int64_t D;                     /* the D of the R_k table */
  uint32_t *d_IF;                /* R_k table: IF[k], k < nIF, per curve */
  uint64_t nIF;
  uint32_t *d_raw1;              /* the number 1 (Montgomery: 1/R) */
  gpu_rns *rns;                  /* middle products */
  int rns_extra;                 /* its EXTRA (blocked middle products) */
  double conv_bytes;             /* memory for one batch of them */
  uint64_t chains;               /* chains per progression (0: automatic) */
  bool coarse;                   /* chain starts by one coarse recurrence */
  bool pool;                     /* stream-ordered allocations */
  bool failed;                   /* an inversion failed for no one curve */
  int (*stop) (void);            /* stop_asap (or NULL), see ed_final */
  cudaMemPool_t mp;              /* ... from this pool (E's own) */
  cudaStream_t st;
  /* every device allocation of ed_walloc not yet given to ed_free, so
     that ed_release can free them all after a gpu_oom */
  mutable std::unordered_set<void *> live;
};

/* GMPECM_EDS_PROF set: time each kind of work (synchronising), printed
   by gpu_eds_destroy */
#include <chrono>
enum { EP_VOP, EP_PSI, EP_UP, EP_HOST, EP_DOWN, EP_REC, EP_PREFIX,
       EP_SETUP, EP_ALLOC, EP_CONV, EP_OTHER, EP_N };
static const char *ep_name[EP_N] = { "elementwise", "psi_single",
                                     "inverse up", "inverse host",
                                     "inverse down", "recurrence", "prefix",
                                     "setup", "alloc/free",
                                     "middle products", "other" };
static struct {
  int on = -1;
  double ms[EP_N] = { 0 };
  long calls[EP_N] = { 0 };
  double psi_k = 0;              /* psi_single indices (per curve) */
  double rec_t = 0;              /* recurrence terms (per curve) */
  std::chrono::steady_clock::time_point t0;
} edp;

static void
ed_pb (const gpu_eds *E)
{
  if (edp.on < 0)
    edp.on = getenv ("GMPECM_EDS_PROF") != NULL;
  if (edp.on)
    {
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      edp.t0 = std::chrono::steady_clock::now ();
    }
}

static void
ed_pe (const gpu_eds *E, int cat)
{
  if (edp.on)
    {
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      edp.ms[cat] += std::chrono::duration<double, std::milli> (
          std::chrono::steady_clock::now () - edp.t0).count ();
      edp.calls[cat]++;
    }
}

static void
ed_free (const gpu_eds *E, void *p)
{
  E->live.erase (p);
  ed_pb (E);
  if (E->pool)
    CUDA_CHECK (cudaFreeAsync (p, E->st));
  else
    CUDA_CHECK (cudaFree (p));
  ed_pe (E, EP_ALLOC);
}

static ed_cst
ed_c (const gpu_eds *E)
{
  ed_cst c;
  c.N = E->d_N;
  c.one = E->d_one;
  c.np0 = E->np0;
  c.n = E->n;
  return c;
}

static ed_opd
ed_o (uint32_t *p, uint64_t sc, uint64_t se)
{
  ed_opd o;
  o.p = p;
  o.sc = sc;
  o.se = se;
  o.lc = o.ch = o.rl = 0;
  return o;
}

/* the least free device memory seen (verbose runs: the memory model's
   check) */
static size_t ed_minfree = 0;
static bool ed_memwatch = false;

static void
ed_watch (void)
{
  if (ed_memwatch)
    {
      size_t fr, tot;
      CUDA_CHECK (cudaMemGetInfo (&fr, &tot));
      if (fr < ed_minfree)
        ed_minfree = fr;
    }
}

/* set by gpu_eds_stage2 (with gpu_rns_oom_throw) while it runs its
   batches: then ed_walloc throws gpu_oom when the device is out of memory,
   and the batch is retried with fewer curves.  Off, as for the tests that
   call gpu_eds_create directly, it exits (CUDA_CHECK) as before. */
static bool ed_oom_throw = false;
/* GMPECM_EDS_OOM_AT=K (development: tests of the retry): the K-th
   allocation while ed_oom_throw is on fails as if the device were out of
   memory, once per gpu_eds_stage2 */
static long ed_oom_at = 0;

/* WORDS 32-bit words of device memory: cudaMalloc, or with
   GMPECM_EDS_POOL stream-ordered from E's own pool (freed blocks are kept
   for reuse until ed_trim gives them back) */
static uint32_t *
ed_walloc (const gpu_eds *E, size_t words)
{
  uint32_t *p = NULL;
  if (ed_oom_throw && ed_oom_at > 0 && --ed_oom_at == 0)
    throw gpu_oom ();
  ed_pb (E);
  cudaError_t e;
  if (E->pool)
    e = cudaMallocFromPoolAsync ((void **) &p, (words ? words : 1) * 4,
                                 E->mp, E->st);
  else
    e = cudaMalloc (&p, (words ? words : 1) * 4);
  if (e == cudaErrorMemoryAllocation && ed_oom_throw)
    {
      /* not sticky: clear it so that the next kernel launch's
         cudaGetLastError does not see it */
      (void) cudaGetLastError ();
      throw gpu_oom ();
    }
  cuda_check (e, E->pool ? "cudaMallocFromPoolAsync" : "cudaMalloc",
              __FILE__, __LINE__);
  E->live.insert (p);
  ed_pe (E, EP_ALLOC);
  ed_watch ();
  return p;
}

/* give the pool's free blocks back to the device: between phases whose
   sizes differ, and for gpu_rns's own allocations */
static void
ed_trim (const gpu_eds *E)
{
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  if (E->pool)
    CUDA_CHECK (cudaMemPoolTrimTo (E->mp, 0));
}

/* After a gpu_oom thrown from E's work: free every allocation E still
   holds, its own (tables, the inversion tree, the curves) and those the
   exception left behind in the functions it unwound, and clear E's
   pointers to them, so that gpu_eds_destroy frees nothing twice.  The host
   side of the unwound functions needs nothing: their mpz_t (ed_inv,
   ed_upload) are initialised after their last device allocation. */
static void
ed_release (gpu_eds *E)
{
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  std::vector<void *> all (E->live.begin (), E->live.end ());
  for (void *p : all)
    ed_free (E, p);
  E->coef.clear ();
  E->d_N = E->d_one = E->d_cv = E->d_raw1 = NULL;
  E->d_tree = NULL;
  E->tree_cap = 0;
  E->d_ks = NULL;
  E->ks_cap = 0;
  E->d_IF = NULL;
  E->nIF = 0;
  E->D = 0;
}

static uint32_t *
ed_alloc (const gpu_eds *E, size_t numbers)
{
  return ed_walloc (E, numbers * E->n);
}

static uint32_t
ed_blk (uint32_t tpi, uint64_t count)
{
  return (uint32_t) ((count * tpi + GPU_TPB - 1) / GPU_TPB);
}

/* number I of BUF (device) */
static uint32_t *
ed_at (const gpu_eds *E, uint32_t *buf, uint64_t i)
{
  return buf + i * E->n;
}

/* host values V (canonical) to Montgomery form at DST (consecutive) */
static void
ed_upload (gpu_eds *E, uint32_t *dst, const mpz_t *v, size_t cnt,
           size_t stride = 1)
{
  std::vector<uint32_t> h (cnt * E->n);
  mpz_t t;
  mpz_init (t);
  for (size_t i = 0; i < cnt; i++)
    {
      mpz_mod (t, v[i], E->N);
      mpz_mul (t, t, E->R);
      mpz_mod (t, t, E->N);
      gpu_to_limbs (&h[i * E->n], E->n, t);
    }
  mpz_clear (t);
  if (stride == 1)
    CUDA_CHECK (cudaMemcpyAsync (dst, h.data (), h.size () * 4,
                                 cudaMemcpyHostToDevice, E->st));
  else
    for (size_t i = 0; i < cnt; i++)
      CUDA_CHECK (cudaMemcpyAsync (ed_at (E, dst, i * stride), &h[i * E->n],
                                   E->n * 4, cudaMemcpyHostToDevice, E->st));
  CUDA_CHECK (cudaStreamSynchronize (E->st));
}

/* the numbers c SC + i, c < C, i < LEN of SRC (device, Montgomery) into
   OUT[c LEN + i], canonical */
static void
ed_download (gpu_eds *E, mpz_t *out, const uint32_t *src, uint64_t sc,
             uint64_t len)
{
  std::vector<uint32_t> h ((size_t) (E->C - 1) * sc * E->n
                           + (size_t) len * E->n);
  CUDA_CHECK (cudaMemcpyAsync (h.data (), src, h.size () * 4,
                               cudaMemcpyDeviceToHost, E->st));
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  for (uint64_t c = 0; c < E->C; c++)
    for (uint64_t i = 0; i < len; i++)
      {
        mpz_ptr r = out[c * len + i];
        gpu_from_limbs (r, &h[(c * sc + i) * E->n], E->n);
        mpz_mul (r, r, E->Rinv);
        mpz_mod (r, r, E->N);
      }
}

static void
ed_vop (gpu_eds *E, int mode, uint64_t len, ed_opd r, ed_opd a,
        ed_opd b, uint64_t C = 0, int alt = 0)
{
  if (C == 0)
    C = E->C;
  uint64_t count = C * len;
  if (count == 0)
    return;
  ed_pb (E);
  E->fv.k->vop<<<ed_blk (E->fv.tpi, count), GPU_TPB, 0, E->st>>> (
       E->fv.tpi, mode, count, len, ed_c (E), r, a, b, alt);
  CUDA_CHECK (cudaGetLastError ());
  ed_pe (E, EP_VOP);
}

/* OUT (c, j) = psi_{KS[j]} */
static void
ed_psi (gpu_eds *E, const std::vector<int64_t> &ks, ed_opd out)
{
  if (ks.empty ())
    return;
  if (ks.size () > E->ks_cap)
    {
      if (E->d_ks != NULL)
        ed_free (E, E->d_ks);
      E->ks_cap = ks.size () * 2;
      E->d_ks = (int64_t *) ed_walloc (E, E->ks_cap * 2);
    }
  CUDA_CHECK (cudaMemcpyAsync (E->d_ks, ks.data (),
                               ks.size () * sizeof (int64_t),
                               cudaMemcpyHostToDevice, E->st));
  edp.psi_k += (double) ks.size ();
  uint64_t w = 32 / E->fp.tpi, Cp = (E->C + w - 1) / w * w;
  uint64_t count = Cp * ks.size ();
  ed_pb (E);
  E->fp.k->psi<<<ed_blk (E->fp.tpi, count), GPU_TPB, 0, E->st>>> (
       E->fp.tpi, E->C, Cp, ks.size (), E->d_ks, ed_c (E), E->d_cv, out);
  CUDA_CHECK (cudaGetLastError ());
  ed_pe (E, EP_PSI);
}

/* Invert the C CNT numbers of BUF (contiguous, curve-major) in place.
   Curves with an element that is not invertible are marked dead (and
   their elements set to 1).  Returns the number of curves newly dead. */
static int
ed_inv (gpu_eds *E, uint32_t *buf, uint64_t cnt)
{
  const uint32_t n = E->n;
  const uint64_t M = E->C * cnt;
  int newdead = 0;
  if (cnt == 0)
    return 0;
  for (uint64_t c = 0; c < E->C; c++)
    if (E->dead[c])
      ed_vop (E, VO_SET1, cnt, ed_o (ed_at (E, buf, c * cnt), 0, 1),
              ed_o (NULL, 0, 0), ed_o (NULL, 0, 0), 1);
  /* the levels take up to M - 1 + log2 M numbers: a tree sized for a
     smaller M is reused only with that margin */
  if (M + 64 > E->tree_cap)
    {
      if (E->d_tree != NULL)
        ed_free (E, E->d_tree);
      E->tree_cap = M + 64;
      E->d_tree = ed_alloc (E, E->tree_cap);
    }
  mpz_t v, t;
  mpz_inits (v, t, NULL);
  for (;;)
    {
      std::vector<uint32_t *> lev (1, buf);
      std::vector<uint64_t> cnts (1, M);
      uint32_t *p = E->d_tree;
      while (cnts.back () > 1)
        {
          uint64_t c = (cnts.back () + 1) / 2;
          ed_pb (E);
          E->fv.k->tree<<<ed_blk (E->fv.tpi, c), GPU_TPB, 0, E->st>>> (
               E->fv.tpi, TR_UP, c, lev.back (), cnts.back (), NULL, p, ed_c (E));
          CUDA_CHECK (cudaGetLastError ());
          ed_pe (E, EP_UP);
          lev.push_back (p);
          cnts.push_back (c);
          p += c * n;
        }
      std::vector<uint32_t> h (n);
      CUDA_CHECK (cudaMemcpyAsync (h.data (), lev.back (), n * 4,
                                   cudaMemcpyDeviceToHost, E->st));
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      gpu_from_limbs (v, h.data (), n);
      mpz_mod (v, v, E->N);
      ed_pb (E);
      int ok = mpz_invert (t, v, E->N);
      ed_pe (E, EP_HOST);
      if (ok)
        {
          /* inverse of v / R in Montgomery form: R^2 / v */
          mpz_mul (t, t, E->R2);
          mpz_mod (t, t, E->N);
          gpu_to_limbs (h.data (), n, t);
          CUDA_CHECK (cudaMemcpyAsync (lev.back (), h.data (), n * 4,
                                       cudaMemcpyHostToDevice, E->st));
          for (size_t l = lev.size () - 1; l > 0; l--)
            {
              ed_pb (E);
              E->fv.k->tree<<<ed_blk (E->fv.tpi, cnts[l]), GPU_TPB, 0, E->st>>> (
                   E->fv.tpi, TR_DOWN, cnts[l], lev[l], cnts[l - 1], lev[l - 1],
                  NULL, ed_c (E));
              CUDA_CHECK (cudaGetLastError ());
              ed_pe (E, EP_DOWN);
            }
          break;
        }
      /* find the curves: product of each curve's elements */
      std::vector<uint32_t> all ((size_t) M * n);
      CUDA_CHECK (cudaMemcpyAsync (all.data (), buf, all.size () * 4,
                                   cudaMemcpyDeviceToHost, E->st));
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      int found = 0;
      for (uint64_t c = 0; c < E->C; c++)
        {
          if (E->dead[c])
            continue;
          mpz_set_ui (v, 1);
          for (uint64_t i = 0; i < cnt; i++)
            {
              gpu_from_limbs (t, &all[(c * cnt + i) * n], n);
              mpz_mul (v, v, t);
              mpz_mod (v, v, E->N);
            }
          mpz_gcd (t, v, E->N);
          if (mpz_cmp_ui (t, 1) != 0)
            {
              E->dead[c] = 1;
              newdead++;
              found = 1;
              if (E->verbose)
                gmp_fprintf (stderr, "GPU EDS: curve %lu: element not "
                             "invertible, gcd %Zd\n", (unsigned long) c, t);
              ed_vop (E, VO_SET1, cnt, ed_o (ed_at (E, buf, c * cnt), 0, 1),
                      ed_o (NULL, 0, 0), ed_o (NULL, 0, 0), 1);
            }
        }
      if (!found)
        {
          /* the product of all is not invertible but no curve's is: N
             has a factor in common with R, or something is wrong.  The
             run fails (gpu_eds_stage2 returns -1 and the CPU takes over);
             the elements become 1 so that the work in flight stays
             defined. */
          fprintf (stderr, "GPU EDS: inversion failed with no culprit\n");
          E->failed = true;
          ed_vop (E, VO_SET1, cnt, ed_o (buf, cnt, 1), ed_o (NULL, 0, 0),
                  ed_o (NULL, 0, 0));
          break;
        }
    }
  mpz_clears (v, t, NULL);
  return newdead;
}

/* A = psi_2s^2 / psi_s^2, B = psi_3s / psi_s of every curve (get_coef):
   AB[2c], AB[2c + 1] */
static uint32_t *
ed_coef (gpu_eds *E, int64_t s)
{
  auto it = E->coef.find (s);
  if (it != E->coef.end ())
    return it->second;
  const uint64_t C = E->C;
  uint32_t *tmp = ed_alloc (E, 3 * C), *iv = ed_alloc (E, C),
           *AB = ed_alloc (E, 2 * C);
  ed_psi (E, { s, 2 * s, 3 * s }, ed_o (tmp, 3, 1));
  ed_vop (E, VO_COPY, 1, ed_o (iv, 1, 0), ed_o (tmp, 3, 0), ed_o (NULL, 0, 0));
  ed_inv (E, iv, 1);
  ed_vop (E, VO_MUL, 1, ed_o (AB, 2, 0), ed_o (ed_at (E, tmp, 1), 3, 0),
          ed_o (iv, 1, 0));
  ed_vop (E, VO_SQR, 1, ed_o (AB, 2, 0), ed_o (AB, 2, 0), ed_o (NULL, 0, 0));
  ed_vop (E, VO_MUL, 1, ed_o (ed_at (E, AB, 1), 2, 0),
          ed_o (ed_at (E, tmp, 2), 3, 0), ed_o (iv, 1, 0));
  ed_free (E, tmp);
  ed_free (E, iv);
  E->coef[s] = AB;
  return AB;
}

/* OUT (c, j) = psi_{e + j step}, j < LEN (curve stride OSC, element
   stride 1), INV (curve stride ISC) their inverses if not NULL.  Returns
   0, or -1 if the progression passes through index 0 (prog). */
static int
ed_prog (gpu_eds *E, uint32_t *out, uint64_t osc, uint32_t *inv,
         uint64_t isc, int64_t e, int64_t step, uint64_t len)
{
  const uint64_t C = E->C;
  if (len == 0)
    return 0;
  if (step != 0 && (-e) % step == 0)
    {
      int64_t j0 = -e / step;
      if (j0 >= 0 && (uint64_t) j0 < len)
        return -1;
    }
  if (step == 0 && e == 0)
    return -1;
  if (len < 8)
    {
      std::vector<int64_t> ks (len);
      for (uint64_t j = 0; j < len; j++)
        ks[j] = e + (int64_t) j * step;
      ed_psi (E, ks, ed_o (out, osc, 1));
      if (inv != NULL)
        {
          uint32_t *T = ed_alloc (E, C * len);
          ed_vop (E, VO_COPY, len, ed_o (T, len, 1), ed_o (out, osc, 1),
                  ed_o (NULL, 0, 0));
          ed_inv (E, T, len);
          ed_vop (E, VO_COPY, len, ed_o (inv, isc, 1), ed_o (T, len, 1),
                  ed_o (NULL, 0, 0));
          ed_free (E, T);
        }
      return 0;
    }
  /* chains of Lc terms: Lc a power of 2 (so the coarse steps Lc step
     repeat and their coefficients are cached), at least ED_LC_MIN, giving
     about enough instances to fill the GPU */
  uint64_t Ch, Lc;
  if (E->chains > 0)
    {
      Ch = E->chains;
      Lc = std::max ((len + Ch - 1) / Ch, (uint64_t) ED_LC_MIN);
    }
  else
    {
      Lc = ED_LC_MIN;
      while (Lc < len && ((len + Lc - 1) / Lc) * C > E->target)
        Lc *= 2;
    }
  if (Lc > len)
    Lc = len;
  Ch = (len + Lc - 1) / Lc;
  const uint64_t Llast = len - (Ch - 1) * Lc;
  uint32_t *AB = ed_coef (E, step);
  uint32_t *st = ed_alloc (E, C * Ch * 4);
  if (Ch == 1)
    ed_psi (E, { e, e + step, e + 2 * step, e + 3 * step }, ed_o (st, 4, 1));
  else if (Ch >= 5 && E->coarse)
    {
      /* the starts of all chains at once: start t of chain h is term h of
         the coarse progression t (step Lc step, from e + t step), and the
         recurrence over the 4 coarse progressions as chains (term h of
         chain t at 4 h + t) leaves them in ST's order.  Chain h < 4 is
         full (Ch >= 5), so the 16 coarse starts are terms. */
      const int64_t S = (int64_t) Lc * step;
      uint32_t *AB2 = ed_coef (E, S);
      std::vector<int64_t> ks (16);
      for (int t = 0; t < 4; t++)
        for (int u = 0; u < 4; u++)
          ks[t * 4 + u] = e + t * step + u * S;
      uint32_t *st2 = ed_alloc (E, C * 16);
      uint32_t *n2 = ed_alloc (E, C * 4 * Ch), *d2 = ed_alloc (E, C * 4 * Ch);
      ed_psi (E, ks, ed_o (st2, 16, 1));
      edp.rec_t += 4.0 * Ch;
      ed_pb (E);
      E->fr.k->rec<<<ed_blk (E->fr.tpi, C * 4), GPU_TPB, 0, E->st>>> (
           E->fr.tpi, C, 4, Ch, 4 * Ch, ed_c (E), n2, d2, st2, AB2);
      CUDA_CHECK (cudaGetLastError ());
      ed_pe (E, EP_REC);
      /* the last chain's missing starts (t >= Llast): 1 / 1 */
      if (Llast < 4)
        for (uint32_t *V : { n2, d2 })
          ed_vop (E, VO_SET1, 4 - Llast,
                  ed_o (ed_at (E, V, 4 * (Ch - 1) + Llast), 4 * Ch, 1),
                  ed_o (NULL, 0, 0), ed_o (NULL, 0, 0));
      ed_inv (E, d2, 4 * Ch);
      ed_vop (E, VO_MUL, 4 * Ch, ed_o (st, 4 * Ch, 1), ed_o (n2, 4 * Ch, 1),
              ed_o (d2, 4 * Ch, 1));
      ed_free (E, st2);
      ed_free (E, n2);
      ed_free (E, d2);
    }
  else
    {
      /* term t of every chain from a coarse progression of step Lc step */
      ed_vop (E, VO_SET1, Ch * 4, ed_o (st, Ch * 4, 1), ed_o (NULL, 0, 0),
              ed_o (NULL, 0, 0));
      uint32_t *cs = ed_alloc (E, C * Ch);
      for (int t = 0; t < 4; t++)
        {
          uint64_t Ct = (uint64_t) t < Llast ? Ch : Ch - 1;
          if (Ct == 0)
            continue;
          int r = ed_prog (E, cs, Ct, NULL, 0, e + t * step,
                           (int64_t) Lc * step, Ct);
          assert (r == 0);
          (void) r;
          ed_vop (E, VO_COPY, Ct, ed_o (ed_at (E, st, t), Ch * 4, 4),
                  ed_o (cs, Ct, 1), ed_o (NULL, 0, 0));
        }
      ed_free (E, cs);
    }
  /* interleaved chains (see ed_rec_kernel): P places per curve */
  const uint64_t P = Ch * Lc;
  edp.rec_t += (double) P;
  uint32_t *num = ed_alloc (E, C * P), *den = ed_alloc (E, C * P);
  ed_pb (E);
  E->fr.k->rec<<<ed_blk (E->fr.tpi, C * Ch), GPU_TPB, 0, E->st>>> (
       E->fr.tpi, C, Ch, Lc, len, ed_c (E), num, den, st, AB);
  CUDA_CHECK (cudaGetLastError ());
  ed_pe (E, EP_REC);
  ed_opd nu = ed_o (num, P, 1), de = ed_o (den, P, 1);
  nu.lc = de.lc = Lc;
  nu.ch = de.ch = Ch;
  if (inv == NULL)
    {
      /* s = num / den */
      ed_inv (E, den, P);
      ed_vop (E, VO_MUL, len, ed_o (out, osc, 1), nu, de);
    }
  else
    {
      /* one inversion of P products q = num den (not of the 2P
         denominators and numerators: half the inversion's tree, no
         copies, the same multiplications): s = num / den = (num/q) num,
         1/s = den / num = (den/q) den.  Q (interleaved as num, den): q,
         then 1/q */
      uint32_t *Q = ed_alloc (E, C * P);
      ed_opd qo = ed_o (Q, P, 1);
      qo.lc = Lc;
      qo.ch = Ch;
      ed_vop (E, VO_MUL, P, ed_o (Q, P, 1), ed_o (num, P, 1),
              ed_o (den, P, 1));
      ed_inv (E, Q, P);
      ed_vop (E, VO_MUL, len, ed_o (out, osc, 1), nu, qo);
      ed_vop (E, VO_MUL, len, ed_o (out, osc, 1), ed_o (out, osc, 1), nu);
      ed_vop (E, VO_MUL, len, ed_o (inv, isc, 1), de, qo);
      ed_vop (E, VO_MUL, len, ed_o (inv, isc, 1), ed_o (inv, isc, 1), de);
      ed_free (E, Q);
    }
  ed_free (E, num);
  ed_free (E, den);
  ed_free (E, st);
  return 0;
}

/* prefix products along each curve: V[i] = V[0] ... V[i], i < LEN.  Short
   ones one instance per curve; long ones in chunks (ed_scan_kernel) so
   that the GPU is filled. */
static void
ed_prefix (gpu_eds *E, ed_opd v, uint64_t len)
{
  const uint64_t C = E->C;
  if (len <= 1)
    return;
  uint64_t Ch = (E->target + C - 1) / C, Lch;
  Lch = (len + Ch - 1) / Ch;
  if (Lch < 32)
    Lch = 32;
  Ch = (len + Lch - 1) / Lch;
  uint32_t *tot = Ch > 1 ? ed_alloc (E, C * Ch) : NULL;
  ed_pb (E);
  if (Ch <= 1)
    E->fr.k->prefix<<<ed_blk (E->fr.tpi, C), GPU_TPB, 0, E->st>>> (
         E->fr.tpi, C, len, ed_c (E), v);
  else
    {
      E->fr.k->scan<<<ed_blk (E->fr.tpi, C * Ch), GPU_TPB, 0, E->st>>> (
           E->fr.tpi, 0, C, Ch, Lch, len, ed_c (E), v, tot);
      CUDA_CHECK (cudaGetLastError ());
      E->fr.k->prefix<<<ed_blk (E->fr.tpi, C), GPU_TPB, 0, E->st>>> (
           E->fr.tpi, C, Ch, ed_c (E), ed_o (tot, Ch, 1));
      CUDA_CHECK (cudaGetLastError ());
      E->fv.k->scan<<<ed_blk (E->fv.tpi, C * len), GPU_TPB, 0, E->st>>> (
           E->fv.tpi, 1, C, Ch, Lch, len, ed_c (E), v, tot);
    }
  CUDA_CHECK (cudaGetLastError ());
  ed_pe (E, EP_PREFIX);
  if (tot != NULL)
    {
      ed_free (E, tot);
    }
}

/* IF (curve stride NMAX): IF[k] = 1/prod_{d=1..k} psi_{dD} (make_IF) */
static int
ed_IF (gpu_eds *E, uint32_t *IF, int64_t D, uint64_t nmax)
{
  const uint64_t C = E->C;
  ed_vop (E, VO_SET1, 1, ed_o (IF, nmax, 0), ed_o (NULL, 0, 0),
          ed_o (NULL, 0, 0));
  if (nmax <= 1)
    return 0;
  uint32_t *seq = ed_alloc (E, C * (nmax - 1));
  int r = ed_prog (E, seq, nmax - 1, ed_at (E, IF, 1), nmax, D, D, nmax - 1);
  if (r == 0)
    {
      ed_prefix (E, ed_o (IF, nmax, 1), nmax);
    }
  ed_free (E, seq);
  return r;
}

/* the R_k table of D for k < NMAX into E (E->d_IF, E->nIF, E->D) */
static int
ed_set_IF (gpu_eds *E, int64_t D, uint64_t nmax)
{
  if (E->d_IF != NULL && E->D == D && E->nIF >= nmax)
    return 0;
  if (E->d_IF != NULL)
    ed_free (E, E->d_IF);
  E->d_IF = ed_alloc (E, E->C * nmax);
  E->nIF = nmax;
  E->D = D;
  return ed_IF (E, E->d_IF, D, nmax);
}

/* longest transform of the middle products: 2^ED_RNS_LG (fewer if N has
   too few primes for it, see gpu_rns_create) */
#define ED_RNS_LG 18

/* memory for one batch of middle products, MB (GMPECM_EDS_CONV_MB): 256
   is as fast as 1024 on a T4 (gpu_dev/eds_plan.md, memory) and leaves
   more for curves */
#define ED_CONV_MB 256.0

/* Y (curve stride YSC, M numbers) <- the middle product of U (curve stride
   USC, N1 numbers) and KER (curve stride KSC, N1 + M - 1 numbers):
     y_i = sum_k u_k ker_{i - k + n1 - 1},  i < M,
   as integer convolutions mod N (Montgomery inputs: y carries one extra R).
   Cyclic transforms of length lb = 2^lg >= N1 + Mb - 1 for blocks of Mb
   targets (the n1 - 1 low outputs take the wrap, as in eds2.c), curves in
   batches that fit E->conv_bytes.  Returns 0, or -1 if N1 is too long. */
static gpu_rns *
ed_rns (gpu_eds *E)
{
  if (E->rns == NULL)
    /* no twisted transforms: ed_mp's sums of products (gpu_rns_muladd) are
       plain pointwise products */
    E->rns = gpu_rns_create (E->N, ED_RNS_LG, 1, E->rns_extra, 0);
  return E->rns;
}

/* PREP (C P 2^LG words, curve-major) <- the transforms of U (curve stride
   USC, N1 numbers) for ed_mp */
static void
ed_mp_prep (gpu_eds *E, uint32_t *prep, uint32_t *u, uint64_t usc,
            uint64_t n1, int lg)
{
  gpu_rns *R = ed_rns (E);
  const uint64_t C = E->C, lb = (uint64_t) 1 << lg;
  const uint32_t NL = (uint32_t) gpu_rns_limbs (R), nw = E->n;
  const uint64_t P = (uint64_t) gpu_rns_primes (R);
  uint64_t B = (uint64_t) (E->conv_bytes / (4.0 * ((double) P * lb
                                                    + (double) NL * n1)));
  if (B < 1)
    B = 1;
  if (B > C)
    B = C;
  uint32_t *Up = ed_walloc (E, B * n1 * NL);
  for (uint64_t g0 = 0; g0 < C; g0 += B)
    {
      const uint64_t Bg = C - g0 < B ? C - g0 : B, t = Bg * n1 * NL;
      ed_pb (E);
      ed_pack_kernel<<<(t + 255) / 256, 256, 0, E->st>>> (
          Up, NL, n1, ed_at (E, u, g0 * usc), nw, usc, n1, Bg);
      CUDA_CHECK (cudaGetLastError ());
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      gpu_rns_prep (R, prep + g0 * P * lb, Up, n1, n1, lg, (int) Bg);
      CUDA_CHECK (cudaDeviceSynchronize ());
      ed_pe (E, EP_CONV);
    }
  ed_free (E, Up);
}

/* LG for a middle product of N1 + M - 1 terms (capped) */
static int
ed_mp_lg (gpu_eds *E, uint64_t L)
{
  gpu_rns *R = ed_rns (E);
  int lg = 0;
  while (((uint64_t) 1 << lg) < L)
    lg++;
  if (lg > gpu_rns_lg (R))
    lg = gpu_rns_lg (R);
  const char *ev = getenv ("GMPECM_EDS_MP_LG");   /* development: blocks */
  if (ev != NULL && atoi (ev) > 0 && atoi (ev) < lg)
    lg = atoi (ev);
  return lg;
}

/* Blocked middle products, for N1 + 1 > 2^LG (u longer than the longest
   transform): u in NBK blocks of H = 2^(LG-1) terms after PAD zeros (u'
   = 0^PAD u), y_i = sum_b sum_{t<H} u'_{bH+t} ker_{i + (NBK-1-b)H + H-1-t},
   so that output block q (H outputs) is sum_b U_b F_{q+NBK-1-b}, F_w the
   transform of ker's window [wH, wH + 2H - 1): one new window transform
   and one inverse per H outputs, the NBK products summed in the transform
   domain (gpu_rns's EXTRA covers NBK H terms).  KER needs N1 + M - 1 +
   PAD numbers (the last PAD meet zeros of u': any value below 2N). */
struct ed_blk_t
{
  int lg;
  uint64_t h, nbk, pad;
};

static ed_blk_t
ed_blocks (uint64_t n1, int lg)
{
  ed_blk_t b;
  b.lg = lg;
  b.h = (uint64_t) 1 << (lg - 1);
  b.nbk = (n1 + b.h - 1) / b.h;
  b.pad = b.nbk * b.h - n1;
  return b;
}

/* UP ([NBK][C][P][2^LG] words) <- the transforms of u's blocks (u: curve
   stride USC, N1 numbers) */
static void
ed_bmp_prep (gpu_eds *E, uint32_t *up, uint32_t *u, uint64_t usc,
             uint64_t n1, int lg)
{
  gpu_rns *R = ed_rns (E);
  const ed_blk_t bk = ed_blocks (n1, lg);
  const uint64_t C = E->C, lb = (uint64_t) 1 << lg, np = bk.nbk * bk.h;
  const uint32_t NL = (uint32_t) gpu_rns_limbs (R), nw = E->n;
  const uint64_t P = (uint64_t) gpu_rns_primes (R);
  uint64_t B = (uint64_t) (E->conv_bytes / (4.0 * ((double) P * lb
                                                    + (double) NL * np)));
  B = std::max ((uint64_t) 1, std::min (B, C));
  uint32_t *Up = ed_walloc (E, B * np * NL);
  for (uint64_t g0 = 0; g0 < C; g0 += B)
    {
      const uint64_t Bg = C - g0 < B ? C - g0 : B, t = Bg * n1 * NL;
      ed_pb (E);
      CUDA_CHECK (cudaMemsetAsync (Up, 0, Bg * np * NL * 4, E->st));
      ed_pack_kernel<<<(t + 255) / 256, 256, 0, E->st>>> (
          Up + bk.pad * NL, NL, np, ed_at (E, u, g0 * usc), nw, usc, n1, Bg);
      CUDA_CHECK (cudaGetLastError ());
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      for (uint64_t b = 0; b < bk.nbk; b++)
        gpu_rns_prep (R, up + (b * C + g0) * P * lb, Up + b * bk.h * NL, np,
                      bk.h, lg, (int) Bg);
      CUDA_CHECK (cudaDeviceSynchronize ());
      ed_pe (E, EP_CONV);
    }
  ed_free (E, Up);
}

/* Y (curve stride YSC) [i], i < M, from u's block transforms UP
   (ed_bmp_prep, 2^LG) and KER (curve stride KSC, N1 + M - 1 + PAD) */
static void
ed_bmp (gpu_eds *E, uint32_t *y, uint64_t ysc, uint32_t *ker, uint64_t ksc,
        uint64_t n1, uint64_t M, const uint32_t *up, int lg)
{
  gpu_rns *R = ed_rns (E);
  const ed_blk_t bk = ed_blocks (n1, lg);
  const uint64_t C = E->C, lb = (uint64_t) 1 << lg, h = bk.h, nbk = bk.nbk;
  const uint64_t Lk = n1 + M - 1 + bk.pad, nq = (M + h - 1) / h;
  const uint32_t NL = (uint32_t) gpu_rns_limbs (R), nw = E->n;
  const uint64_t P = (uint64_t) gpu_rns_primes (R);
  /* per curve: the window ring and the sum, packed ker and outputs */
  const double per = 4.0 * ((double) (nbk + 1) * P * lb
                            + (double) NL * (Lk + M));
  uint64_t B = (uint64_t) (E->conv_bytes / per);
  B = std::max ((uint64_t) 1, std::min (B, C));
  uint32_t *Kp = ed_walloc (E, B * Lk * NL), *Yp = ed_walloc (E, B * M * NL);
  uint32_t *F = ed_walloc (E, B * nbk * P * lb), *Y = ed_walloc (E, B * P * lb);
  for (uint64_t g0 = 0; g0 < C; g0 += B)
    {
      const uint64_t Bg = C - g0 < B ? C - g0 : B;
      const int rows = (int) (Bg * P);
      uint64_t t = Bg * Lk * NL;
      ed_pb (E);
      ed_pack_kernel<<<(t + 255) / 256, 256, 0, E->st>>> (
          Kp, NL, Lk, ed_at (E, ker, g0 * ksc), nw, ksc, Lk, Bg);
      CUDA_CHECK (cudaGetLastError ());
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      for (uint64_t w = 0; w < nq + nbk - 1; w++)
        {
          const uint64_t nk = std::min (2 * h - 1, Lk - w * h);
          gpu_rns_prep (R, F + (w % nbk) * B * P * lb, Kp + w * h * NL, Lk,
                        nk, lg, (int) Bg);
          if (w + 1 < nbk)
            continue;
          const uint64_t q = w + 1 - nbk, Mq = std::min (h, M - q * h);
          for (uint64_t b = 0; b < nbk; b++)
            {
              const uint32_t *Ub = up + (b * C + g0) * P * lb;
              const uint32_t *Fw = F + ((q + nbk - 1 - b) % nbk) * B * P * lb;
              if (b == 0)
                gpu_rns_mul (R, Y, Ub, Fw, lb, rows, lb, 0);
              else
                gpu_rns_muladd (R, Y, Ub, Fw, lb, rows, lb);
            }
          gpu_rns_ntt (R, Y, lb, rows, lg, 1, 1);
          gpu_rns_to_z (R, Yp + q * h * NL, M, Y + (h - 1), lb, Mq,
                        (int) Bg);
        }
      ed_watch ();
      CUDA_CHECK (cudaDeviceSynchronize ());
      t = Bg * M * nw;
      ed_pack_kernel<<<(t + 255) / 256, 256, 0, E->st>>> (
          ed_at (E, y, g0 * ysc), nw, ysc, Yp, NL, M, M, Bg);
      CUDA_CHECK (cudaGetLastError ());
      ed_pe (E, EP_CONV);
    }
  for (uint32_t *x : { Kp, Yp, F, Y })
    ed_free (E, x);
}

/* the final shift of a home window of N terms with transforms of length L:
   blocked (ed_bmp: L / 2 giant steps per transform) when unblocked would
   give fewer than L / 4 (or cannot run) */
static bool
ed_blocked (uint64_t n, uint64_t l)
{
  return l < n + 1 || 4 * (l - n + 1) < l;
}

/* whether ed_mp (without PREP0) blocks a middle product of N1 + M - 1 = L
   terms with transforms of length LB: when it must (N1 + 1 > LB), or when
   L does not fit one transform and ed_blocked (the build's shifts with
   N1 just under LB: blocks of LB - N1 + 1 outputs would be short) */
static bool
ed_mp_blk (uint64_t n1, uint64_t L, uint64_t lb)
{
  return lb < n1 + 1 || (L > lb && ed_blocked (n1, lb));
}

/* the numbers ed_mp's KER needs past N1 + M - 1 (blocked: PAD), 0 if not
   blocked */
static uint64_t
ed_mp_pad (gpu_eds *E, uint64_t n1, uint64_t M)
{
  const int lg = ed_mp_lg (E, n1 + M - 1);
  if (!ed_mp_blk (n1, n1 + M - 1, (uint64_t) 1 << lg))
    return 0;
  return ed_blocks (n1, lg).pad;
}

/* PREP0 not NULL: U's transforms of length 2^LG0 from ed_mp_prep (U
   unused), or (blocked, ed_blocked (N1, 2^LG0)) from ed_bmp_prep.  Without
   PREP0, blocked by ed_mp_blk: KER then needs ed_mp_pad more numbers. */
static int
ed_mp (gpu_eds *E, uint32_t *y, uint64_t ysc, uint32_t *u, uint64_t usc,
       uint64_t n1, uint32_t *ker, uint64_t ksc, uint64_t M,
       const uint32_t *prep0 = NULL, int lg0 = 0)
{
  gpu_rns *R = ed_rns (E);
  const uint64_t C = E->C, L = n1 + M - 1;
  const uint32_t NL = (uint32_t) gpu_rns_limbs (R), nw = E->n;
  const uint64_t P = (uint64_t) gpu_rns_primes (R);
  const int lg = prep0 != NULL ? lg0 : ed_mp_lg (E, L);
  const uint64_t lb = (uint64_t) 1 << lg;
  if (prep0 != NULL ? ed_blocked (n1, lb) : ed_mp_blk (n1, L, lb))
    {
      if (lg < 2)
        return -1;
      uint32_t *up = (uint32_t *) prep0;
      if (prep0 == NULL)
        {
          up = ed_walloc (E, ed_blocks (n1, lg).nbk * C * P * lb);
          ed_bmp_prep (E, up, u, usc, n1, lg);
        }
      ed_bmp (E, y, ysc, ker, ksc, n1, M, up, lg);
      if (prep0 == NULL)
        ed_free (E, up);
      return 0;
    }
  const uint64_t Mb = lb - n1 + 1;
  /* per curve: gpu_rns's transform scratch (kept between calls), u's
     transforms unless given, packed u, kernel and outputs */
  const double per = 4.0 * ((prep0 != NULL ? 1.0 : 2.0) * P * lb
                             + (double) NL * (n1 + L + M));
  uint64_t B = (uint64_t) (E->conv_bytes / per);
  if (B < 1)
    B = 1;
  if (B > C)
    B = C;
  uint32_t *Up = NULL, *Kp, *Yp, *prep = NULL;
  if (prep0 == NULL)
    {
      Up = ed_walloc (E, B * n1 * NL);
      prep = ed_walloc (E, B * P * lb);
    }
  Kp = ed_walloc (E, B * L * NL);
  Yp = ed_walloc (E, B * M * NL);
  for (uint64_t g0 = 0; g0 < C; g0 += B)
    {
      const uint64_t Bg = C - g0 < B ? C - g0 : B;
      uint64_t t;
      ed_pb (E);
      if (prep0 == NULL)
        {
          t = Bg * n1 * NL;
          ed_pack_kernel<<<(t + 255) / 256, 256, 0, E->st>>> (
              Up, NL, n1, ed_at (E, u, g0 * usc), nw, usc, n1, Bg);
        }
      t = Bg * L * NL;
      ed_pack_kernel<<<(t + 255) / 256, 256, 0, E->st>>> (
          Kp, NL, L, ed_at (E, ker, g0 * ksc), nw, ksc, L, Bg);
      CUDA_CHECK (cudaGetLastError ());
      CUDA_CHECK (cudaStreamSynchronize (E->st));
      const uint32_t *pp = prep0 != NULL ? prep0 + g0 * P * lb : prep;
      if (prep0 == NULL)
        gpu_rns_prep (R, prep, Up, n1, n1, lg, (int) Bg);
      for (uint64_t i0 = 0; i0 < M; i0 += Mb)
        {
          const uint64_t Mj = M - i0 < Mb ? M - i0 : Mb;
          gpu_rns_conv_prep (R, Yp + i0 * NL, M, n1 - 1, Mj, Kp + i0 * NL, L,
                             n1 + Mj - 1, pp, 1, lg, (int) Bg);
        }
      ed_watch ();
      CUDA_CHECK (cudaDeviceSynchronize ());
      t = Bg * M * nw;
      ed_pack_kernel<<<(t + 255) / 256, 256, 0, E->st>>> (
          ed_at (E, y, g0 * ysc), nw, ysc, Yp, NL, M, M, Bg);
      CUDA_CHECK (cudaGetLastError ());
      ed_pe (E, EP_CONV);
    }
  for (uint32_t *x : { Up, Kp, Yp, prep })
    if (x != NULL)
      ed_free (E, x);
  return 0;
}

/* The shift (I3), as eds2.c's shift: OUT (curve stride OSC) gets
   Theta_S[w0 + iD], i < M, from T (curve stride TSC), T[j] =
   Theta_S[v0 + jD], j < N1, S symmetric with |S| = N1; D and the R_k
   table from E (ed_set_IF, nIF >= N1).  Exact.  Returns 0, or -1 for
   eds2.c's errors (c out of range or 0, a target on the source grid, a
   progression through psi_0, a too long transform). */
static int
ed_shift (gpu_eds *E, uint32_t *out, uint64_t osc, uint32_t *T,
          uint64_t tsc, uint64_t n1, int64_t v0, int64_t w0, uint64_t M)
{
  const uint64_t C = E->C;
  const int64_t D = E->D;
  if (n1 > E->nIF || M == 0)
    return -1;
  double t1 = (double) n1 * (double) v0;
  double t2 = (double) D * ((double) n1 * (double) (n1 - 1) / 2.0);
  if (fabs (t1) > 0x1p60 || fabs (t2) > 0x1p60
      || fabs (t1 + t2) > (double) (INT64_MAX / 4))
    return -1;
  const int64_t c = -((int64_t) n1 * v0 + D * (int64_t) (n1 * (n1 - 1) / 2));
  if (c == 0)
    return -1;
  const int64_t delta = w0 - v0;
  if (delta % D == 0)
    {
      int64_t d0 = -delta / D;
      if (d0 >= -(int64_t) (n1 - 1) && d0 <= (int64_t) M - 1)
        return -1;
    }
  const uint64_t L = n1 + M - 1;
  const int64_t e0 = delta - (int64_t) (n1 - 1) * D;
  uint64_t Ls, boff = 0;
  uint32_t *seq, *sinv, *bseq = NULL;
  int r;
  /* a(d) = psi_{delta + dD}, d = -(n1-1) .. M-1, with inverses;
     b(d) = a(d - c/D) */
  if (c % D == 0 && -c / D >= 0)
    {
      boff = (uint64_t) (-c / D);
      Ls = L + boff;
      seq = ed_alloc (E, C * Ls);
      sinv = ed_alloc (E, C * Ls);
      r = ed_prog (E, seq, Ls, sinv, Ls, e0, D, Ls);
    }
  else
    {
      Ls = L;
      seq = ed_alloc (E, C * Ls);
      sinv = ed_alloc (E, C * Ls);
      bseq = ed_alloc (E, C * L);
      r = ed_prog (E, seq, Ls, sinv, Ls, e0, D, L);
      if (r == 0)
        r = ed_prog (E, bseq, L, NULL, 0, e0 - c, D, L);
    }
  uint32_t *tb = NULL, *u = NULL, *ker = NULL, *kp = NULL;
  if (r != 0)
    goto done;
  {
    const ed_opd none = ed_o (NULL, 0, 0);
    const ed_opd bo = bseq != NULL ? ed_o (bseq, L, 1)
                                   : ed_o (ed_at (E, seq, boff), Ls, 1);
    /* t = 1/psi_{-c} / R (the extra R of the convolution) */
    tb = ed_alloc (E, C);
    ed_psi (E, { -c }, ed_o (tb, 1, 1));
    ed_inv (E, tb, 1);
    ed_vop (E, VO_MUL, 1, ed_o (tb, 1, 0), ed_o (tb, 1, 0),
            ed_o (E->d_raw1, 0, 0));
    /* u_k = T_k t / R_k, 1/R_k = IF[k] IF[n1-1-k] (-1)^(n1-1-k) */
    u = ed_alloc (E, C * n1);
    ed_opd rev = ed_o (E->d_IF, E->nIF, 1);
    rev.rl = n1;
    ed_vop (E, VO_MUL, n1, ed_o (u, n1, 1), ed_o (E->d_IF, E->nIF, 1), rev,
            0, ((n1 - 1) & 1) ? 2 : 1);
    ed_vop (E, VO_MUL, n1, ed_o (u, n1, 1), ed_o (u, n1, 1),
            ed_o (tb, 1, 0));
    ed_vop (E, VO_MUL, n1, ed_o (u, n1, 1), ed_o (u, n1, 1),
            ed_o (T, tsc, 1));
    /* ker = b / a (blocked: then zeros) */
    const uint64_t kp_ = ed_mp_pad (E, n1, M), Lk = L + kp_;
    ker = ed_alloc (E, C * Lk);
    if (kp_ > 0)
      CUDA_CHECK (cudaMemsetAsync (ker, 0, C * Lk * E->n * 4, E->st));
    ed_vop (E, VO_MUL, L, ed_o (ker, Lk, 1), bo, ed_o (sinv, Ls, 1));
    r = ed_mp (E, out, osc, u, n1, n1, ker, Lk, M);
    if (r != 0)
      goto done;
    /* out_i *= prod_{j < n1} a(i - j): prefix products of a(0..n1-1),
       then a(j) / a(j - n1) */
    kp = ed_alloc (E, C * L);
    ed_vop (E, VO_COPY, n1, ed_o (kp, L, 1), ed_o (seq, Ls, 1), none);
    if (M > 1)
      ed_vop (E, VO_MUL, M - 1, ed_o (ed_at (E, kp, n1), L, 1),
              ed_o (ed_at (E, seq, n1), Ls, 1), ed_o (sinv, Ls, 1));
    ed_prefix (E, ed_o (kp, L, 1), L);
    ed_vop (E, VO_MUL, M, ed_o (out, osc, 1), ed_o (out, osc, 1),
            ed_o (ed_at (E, kp, n1 - 1), L, 1));
  }
 done:
  for (uint32_t *x : { seq, sinv, bseq, tb, u, ker, kp })
    if (x != NULL)
      ed_free (E, x);
  return r;
}

/* ---- the stage 2 (eds2.c's build_home, final_shift, eds_stage2) -------- */

struct ed_summand { int64_t s; int f; };

/* eds2.c's summands (): the summands of Z(D), odd f first (largest first),
   f = 2 last; -1 if D is unsuitable */
static int
ed_summands (int64_t D, ed_summand *sm)
{
  int64_t ps[32], d = D / 2;
  int np = 0, ns = 0;
  if (D < 6 || D % 4 != 2)
    return -1;
  for (int64_t q = 3; d > 1; q += 2)
    if (d % q == 0)
      {
        ps[np++] = q;
        d /= q;
        if (d % q == 0)
          return -1;
      }
  if (np == 0)
    return -1;
  for (int i = 0; i < np; i++)
    {
      int64_t p = ps[i], s = D / p, rest = p - 1, m = p - 1;
      for (int64_t q = 2; m > 1; q++)
        while (m % q == 0)
          {
            m /= q;
            rest /= q;
            sm[ns].s = s * rest;
            sm[ns].f = (int) q;
            ns++;
          }
    }
  for (int i = 1; i < ns; i++)
    {
      ed_summand x = sm[i];
      int j = i - 1;
      while (j >= 0 && ((sm[j].f == 2 && x.f != 2) ||
                        ((sm[j].f == 2) == (x.f == 2) && sm[j].f < x.f)))
        {
          sm[j + 1] = sm[j];
          j--;
        }
      sm[j + 1] = x;
    }
  return ns;
}

static int64_t
ed_window (uint64_t n)
{
  return (n % 2 == 0) ? -(int64_t) (n / 2) + 1 : -(int64_t) ((n - 1) / 2);
}

/* the home window: T (curve stride n), T[i] = Theta_S[(2(k0+i)+1) h] */
struct ed_home {
  uint32_t *T;
  uint64_t n;
  int64_t k0;
};

/* OUT (curve stride OSC) [i] = Theta_S[(2(kstart+i)+1) h], i < CNT
   (get_home): Theta_S[-x] = (-1)^n Theta_S[x], and a shift for the indices
   past the window */
static int
ed_get_home (gpu_eds *E, uint32_t *out, uint64_t osc, const ed_home &H,
             int64_t kstart, uint64_t cnt)
{
  const int64_t h = E->D / 2, n = (int64_t) H.n, rbeg = H.k0 + n;
  const int64_t kend = kstart + (int64_t) cnt - 1;
  const ed_opd none = ed_o (NULL, 0, 0);
  int64_t rmax = INT64_MIN;
  if (kend >= H.k0)
    rmax = kend;
  if (kstart < H.k0)
    rmax = std::max (rmax, -1 - kstart);
  assert (kstart >= H.k0 || -1 - std::min (kend, H.k0 - 1) >= H.k0);
  /* X[r - k0], r = k0 .. max (rmax, rbeg - 1): the window, then the
     extension */
  const uint64_t Mext = rmax >= rbeg ? (uint64_t) (rmax - rbeg + 1) : 0;
  const uint64_t xs = H.n + Mext;
  uint32_t *X = H.T;
  uint64_t xsc = H.n;
  int r = 0;
  if (Mext > 0)
    {
      X = ed_alloc (E, E->C * xs);
      xsc = xs;
      ed_vop (E, VO_COPY, H.n, ed_o (X, xs, 1), ed_o (H.T, H.n, 1), none);
      r = ed_shift (E, ed_at (E, X, H.n), xs, H.T, H.n, H.n,
                    (2 * H.k0 + 1) * h, (2 * rbeg + 1) * h, Mext);
    }
  if (r == 0)
    {
      /* k >= k0: X[k - k0] */
      const int64_t kd = std::max (kstart, H.k0);
      if (kend >= kd)
        ed_vop (E, VO_COPY, (uint64_t) (kend - kd + 1),
                ed_o (ed_at (E, out, kd - kstart), osc, 1),
                ed_o (ed_at (E, X, kd - H.k0), xsc, 1), none);
      /* k < k0: (-1)^n X[-1 - k - k0] */
      const int64_t km = std::min (kend, H.k0 - 1);
      if (km >= kstart)
        {
          ed_opd rv = ed_o (X, xsc, 1);
          rv.rl = (uint64_t) (-kstart - H.k0);
          ed_vop (E, (H.n % 2) ? VO_NEG : VO_COPY,
                  (uint64_t) (km - kstart + 1), ed_o (out, osc, 1), rv, none);
        }
    }
  if (X != H.T)
    {
      ed_free (E, X);
    }
  return r;
}

/* Theta_Z on the home window (build_home); the R_k table must cover phi */
static int
ed_build_home (gpu_eds *E, ed_home &H)
{
  ed_summand sm[64];
  const int ns = ed_summands (E->D, sm);
  const int64_t h = E->D / 2, D = E->D;
  const uint64_t C = E->C;
  const ed_opd none = ed_o (NULL, 0, 0);
  int r = 0;
  if (ns < 0)
    return -1;
  H.T = NULL;
  H.n = 1;
  H.k0 = 0;
  for (int si = 0; si < ns && r == 0; si++)
    {
      const int64_t s = sm[si].s;
      const int f = sm[si].f;
      const uint64_t n2 = H.n * (uint64_t) f;
      const int64_t k0n = ed_window (n2);
      const bool neg = (H.n % 2) != 0;
      bool first = true;
      uint32_t *newT = ed_alloc (E, C * n2);
      for (int ai = 1; ai <= f && r == 0; ai++)
        {
          const int64_t a = s * (2 * ai - f - 1);
          if (a < 0)
            continue;
          if (a == 0)
            {
              uint32_t *vals = ed_alloc (E, C * n2);
              r = H.T == NULL
                  ? ed_prog (E, vals, n2, NULL, 0, (2 * k0n + 1) * h, D, n2)
                  : ed_get_home (E, vals, n2, H, k0n, n2);
              if (r == 0)
                ed_vop (E, first ? VO_COPY : VO_MUL, n2, ed_o (newT, n2, 1),
                        ed_o (vals, n2, 1),
                        first ? none : ed_o (newT, n2, 1));
              ed_free (E, vals);
            }
          else
            {
              const int64_t jlo = std::min (k0n, -1 - (k0n + (int64_t) n2 - 1));
              const int64_t jhi = std::max (k0n + (int64_t) n2 - 1, -1 - k0n);
              const uint64_t M = (uint64_t) (jhi - jlo + 1);
              const int64_t w0 = (2 * jlo + 1) * h - a;
              uint32_t *vals = ed_alloc (E, C * M);
              r = H.T == NULL
                  ? ed_prog (E, vals, M, NULL, 0, w0, D, M)
                  : ed_shift (E, vals, M, H.T, H.n, H.n,
                              (2 * H.k0 + 1) * h, w0, M);
              if (r == 0)
                {
                  /* t_k = vals[k - jlo] vals[-1 - k - jlo] (-1)^n,
                     k = k0n + i */
                  ed_opd lo = ed_o (ed_at (E, vals, k0n - jlo), M, 1);
                  ed_opd hi = ed_o (vals, M, 1);
                  hi.rl = (uint64_t) (-k0n - jlo);
                  if (first)
                    ed_vop (E, VO_MUL, n2, ed_o (newT, n2, 1), lo, hi);
                  else
                    {
                      ed_vop (E, VO_MUL, n2, ed_o (newT, n2, 1),
                              ed_o (newT, n2, 1), lo);
                      ed_vop (E, VO_MUL, n2, ed_o (newT, n2, 1),
                              ed_o (newT, n2, 1), hi);
                    }
                  if (neg)
                    ed_vop (E, VO_NEG, n2, ed_o (newT, n2, 1),
                            ed_o (newT, n2, 1), none);
                }
              ed_free (E, vals);
            }
          first = false;
        }
      if (H.T != NULL)
        {
          ed_free (E, H.T);
        }
      H.T = newT;
      H.n = n2;
      H.k0 = k0n;
      ed_trim (E);
    }
  return r;
}

/* ACC (C numbers) *= the product of V (curve stride VSC, LEN numbers);
   V is overwritten (prefix products) */
static void
ed_acc_prod (gpu_eds *E, uint32_t *acc, uint32_t *v, uint64_t vsc,
             uint64_t len)
{
  if (len == 0)
    return;
  ed_prefix (E, ed_o (v, vsc, 1), len);
  ed_vop (E, VO_MUL, 1, ed_o (acc, 1, 0), ed_o (acc, 1, 0),
          ed_o (ed_at (E, v, len - 1), vsc, 0));
}

/* blocked final shift: giant steps per block, in units of the padded
   home window (GMPECM_EDS_BMUL, development) */
static uint64_t
ed_bmul (void)
{
  const char *ev = getenv ("GMPECM_EDS_BMUL");
  return ev != NULL && atoi (ev) > 0 ? (uint64_t) atoi (ev) : 1;
}

/* ACC *= prod_{m in [ms, me)} y_m (final_shift): the final shift of the
   home window in blocks of Mb = l - n + 1 giant steps that share u's
   transform; each block's sequence window keeps the last 2n - 1 terms of
   the previous one */
static int
ed_final (gpu_eds *E, const ed_home &H, int64_t ms, int64_t me, uint64_t l,
          uint32_t *acc)
{
  const uint64_t C = E->C, n = H.n;
  const int64_t D = E->D;
  const ed_opd none = ed_o (NULL, 0, 0);
  if (me <= ms)
    return 0;
  if (ms < H.k0 + (int64_t) n || n > E->nIF)
    return -1;
  int lg = 0;
  while (((uint64_t) 1 << lg) < l)
    lg++;
  if (((uint64_t) 1 << lg) != l || lg > gpu_rns_lg (ed_rns (E)) || lg < 2)
    return -1;
  /* blocked (ed_bmp) when n + 1 > l, or when l - n + 1 giant steps per
     transform would be under l / 4 (ed_blocked): blocks of about n giant
     steps, and PAD more terms of the sequence */
  const bool blk = ed_blocked (n, l);
  const ed_blk_t bk = ed_blocks (n, lg);
  const uint64_t pad = blk ? bk.pad : 0;
  uint64_t Mmax = blk ? bk.nbk * bk.h * ed_bmul () : l - n + 1;
  if ((uint64_t) (me - ms) < Mmax)
    Mmax = (uint64_t) (me - ms);
  const uint64_t W = Mmax + 2 * n - 1 + pad, keep = 2 * n - 1 + pad;
  const uint64_t Lk = Mmax + n - 1 + pad;
  const uint64_t P = (uint64_t) gpu_rns_primes (ed_rns (E));
  /* u_k = T_k / R_k / R (the convolution's extra R) */
  uint32_t *u = ed_alloc (E, C * n), *prep;
  {
    ed_opd rev = ed_o (E->d_IF, E->nIF, 1);
    rev.rl = n;
    ed_vop (E, VO_MUL, n, ed_o (u, n, 1), ed_o (E->d_IF, E->nIF, 1), rev,
            0, ((n - 1) & 1) ? 2 : 1);
    ed_vop (E, VO_MUL, n, ed_o (u, n, 1), ed_o (u, n, 1),
            ed_o (E->d_raw1, 0, 0));
    ed_vop (E, VO_MUL, n, ed_o (u, n, 1), ed_o (u, n, 1),
            ed_o (H.T, n, 1));
  }
  prep = ed_walloc (E, (blk ? bk.nbk : 1) * C * P * l);
  if (blk)
    ed_bmp_prep (E, prep, u, n, n, lg);
  else
    ed_mp_prep (E, prep, u, n, n, lg);
  ed_free (E, u);
  /* TMP, KER and Y live only where needed, so that they are not held
     during the progression (with its inversion: the peak) */
  uint32_t *A = ed_alloc (E, C * W), *IA = ed_alloc (E, C * W);
  uint64_t have = 0;
  int r = 0;
  for (int64_t s0 = ms; s0 < me && r == 0; )
    {
      if (E->stop != NULL && E->stop ())
        {
          r = 2;
          break;
        }
      const uint64_t Mb = std::min (Mmax, (uint64_t) (me - s0));
      const uint64_t L = n + Mb - 1 + pad;
      /* A[p] = psi_{jD}, j = jbase + p */
      const int64_t jbase = s0 - H.k0 - (int64_t) n + 1;
      if (have > 0)
        {
          const uint64_t off = have - keep;
          uint32_t *tmp = ed_alloc (E, C * keep);
          for (uint32_t *V : { A, IA })
            {
              ed_vop (E, VO_COPY, keep, ed_o (tmp, keep, 1),
                      ed_o (ed_at (E, V, off), W, 1), none);
              ed_vop (E, VO_COPY, keep, ed_o (V, W, 1), ed_o (tmp, keep, 1),
                      none);
            }
          ed_free (E, tmp);
          have = keep;
        }
      if (have < Mb + 2 * n - 1 + pad)
        {
          const uint64_t need = Mb + 2 * n - 1 + pad - have;
          r = ed_prog (E, ed_at (E, A, have), W, ed_at (E, IA, have), W,
                       (jbase + (int64_t) have) * D, D, need);
          have += need;
        }
      if (r != 0)
        break;
      /* ker_i = A[i + n] / A[i] */
      uint32_t *ker = ed_alloc (E, C * Lk);
      uint32_t *y = ed_alloc (E, C * Mmax);
      ed_vop (E, VO_MUL, L, ed_o (ker, Lk, 1),
              ed_o (ed_at (E, A, n), W, 1), ed_o (IA, W, 1));
      r = ed_mp (E, y, Mmax, NULL, 0, n, ker, Lk, Mb, prep, lg);
      if (r == 0)
        ed_acc_prod (E, acc, y, Mmax, Mb);
      ed_free (E, ker);
      ed_free (E, y);
      s0 += (int64_t) Mb;
    }
  for (uint32_t *x : { A, IA })
    ed_free (E, x);
  ed_free (E, prep);
  return r;
}

/* eds_stage2 from the curve setup on: ACC (C numbers) <- prod_{home m}
   Theta_Z((2m+1)h) prod_{final m} y_m, for giant steps m0 .. m1.  Returns
   0, or -1 for eds2.c's errors. */
static int
ed_stage2 (gpu_eds *E, int64_t D, int64_t m0, int64_t m1, uint64_t l,
           uint32_t *acc)
{
  ed_summand sm[64];
  if (ed_summands (D, sm) < 0)
    return -1;
  int64_t phi = 1;
  {
    int64_t d = D / 2;
    for (int64_t q = 3; d > 1; q += 2)
      if (d % q == 0)
        {
          phi *= q - 1;
          d /= q;
        }
  }
  const int64_t kn = ed_window ((uint64_t) phi) + phi;
  ed_vop (E, VO_SET1, 1, ed_o (acc, 1, 0), ed_o (NULL, 0, 0),
          ed_o (NULL, 0, 0));
  int r = ed_set_IF (E, D, (uint64_t) phi);
  ed_home H;
  H.T = NULL;
  if (r == 0)
    r = ed_build_home (E, H);
  if (r == 0 && (H.n != (uint64_t) phi || H.k0 + (int64_t) H.n != kn))
    r = -1;
  if (r == 0)
    {
      /* giant steps inside the home window */
      const int64_t he = std::min (m1, kn - 1);
      if (he >= m0)
        {
          if (m0 < H.k0)
            r = -1;
          else
            {
              const uint64_t cnt = (uint64_t) (he - m0 + 1);
              uint32_t *v = ed_alloc (E, E->C * cnt);
              ed_vop (E, VO_COPY, cnt, ed_o (v, cnt, 1),
                      ed_o (ed_at (E, H.T, m0 - H.k0), H.n, 1),
                      ed_o (NULL, 0, 0));
              ed_acc_prod (E, acc, v, cnt, cnt);
              ed_free (E, v);
            }
        }
      if (r == 0 && m1 >= kn)
        {
          ed_trim (E);
          r = ed_final (E, H, std::max (m0, kn), m1 + 1, l, acc);
        }
    }
  if (H.T != NULL)
    {
      ed_free (E, H.T);
    }
  if (r == 0 && E->failed)
    r = -1;
  return r;
}

/* ---- API --------------------------------------------------------------- */

/* The kernels of one family for numbers of n = TPI L limbs: ENV=T
   (development) forces T threads per number; else PREF threads per
   number if those kernels exist (on a T4 at c200: psi_single fastest solo,
   recurrence and vector ops with 2 threads), else the shape of E. */
static void
ed_family (const gpu_eds *E, const char *env, uint32_t pref,
           const ed_kset **k, uint32_t *tpi)
{
  const char *ev = getenv (env);
  uint32_t t = ev != NULL ? (uint32_t) atoi (ev) : pref;
  if (t >= 1 && E->n % t == 0 && ed_kset_for (t, E->n / t) != NULL)
    {
      *k = ed_kset_for (t, E->n / t);
      *tpi = t;
    }
  else
    {
      *k = E->k;
      *tpi = E->tpi;
    }
}

gpu_eds *
gpu_eds_create (const mpz_t N, int C, int verbose, uint32_t tpi, uint32_t L)
{
  uint32_t need = (uint32_t) ((mpz_sizeinbase (N, 2) + 4 + 31) / 32);
  /* a shape given by the caller (tests) is used by every family */
  const bool given = tpi != 0 && L != 0 && ed_kset_for (tpi, L) != NULL
                     && tpi * L >= need;
  if (!given && !ed_shape (need, &tpi, &L))
    return NULL;
  gpu_eds *E = new gpu_eds;
  E->tpi = tpi;
  E->L = L;
  E->n = tpi * L;
  E->C = (uint64_t) C;
  E->verbose = verbose;
  E->k = ed_kset_for (tpi, L);
  ed_family (E, "GMPECM_EDS_SHAPE_VEC", given ? tpi : 2, &E->fv.k,
             &E->fv.tpi);
  ed_family (E, "GMPECM_EDS_SHAPE_PSI", given ? tpi : 1, &E->fp.k,
             &E->fp.tpi);
  ed_family (E, "GMPECM_EDS_SHAPE_REC", given ? tpi : 2, &E->fr.k,
             &E->fr.tpi);
  E->d_tree = NULL;
  E->tree_cap = 0;
  E->D = 0;
  E->d_IF = NULL;
  E->nIF = 0;
  E->rns = NULL;
  E->rns_extra = 0;
  {
    const char *ev = getenv ("GMPECM_EDS_CONV_MB");   /* development */
    E->conv_bytes = (ev != NULL ? atof (ev) : ED_CONV_MB) * 1048576.0;
  }
  E->d_ks = NULL;
  E->ks_cap = 0;
  E->dead.assign (C, 0);
  E->failed = false;
  E->stop = NULL;
  {
    int dev;
    cudaDeviceProp pr;
    CUDA_CHECK (cudaGetDevice (&dev));
    CUDA_CHECK (cudaGetDeviceProperties (&pr, dev));
    /* two full loads of threads */
    E->target = 2 * (uint64_t) pr.multiProcessorCount
                * pr.maxThreadsPerMultiProcessor / E->fr.tpi;
    const char *ev = getenv ("GMPECM_EDS_CHAINS");    /* development */
    E->chains = ev != NULL ? strtoull (ev, NULL, 10) : 0;
    E->coarse = getenv ("GMPECM_EDS_OLDSTARTS") == NULL; /* development */
    int pools = 0;
    CUDA_CHECK (cudaDeviceGetAttribute (&pools,
                                        cudaDevAttrMemoryPoolsSupported, dev));
    /* a stream-ordered pool measured 12% slower than cudaMalloc on a T4
       (c200, B2 1e9), so it is opt-in */
    E->pool = pools && getenv ("GMPECM_EDS_POOL") != NULL; /* development */
    if (E->pool)
      {
        /* a pool of E's own (the device's default pool is shared by the
           process), keeping freed blocks until ed_trim */
        cudaMemPoolProps pp;
        memset (&pp, 0, sizeof (pp));
        pp.allocType = cudaMemAllocationTypePinned;
        pp.location.type = cudaMemLocationTypeDevice;
        pp.location.id = dev;
        CUDA_CHECK (cudaMemPoolCreate (&E->mp, &pp));
        uint64_t thr = UINT64_MAX;
        CUDA_CHECK (cudaMemPoolSetAttribute (
            E->mp, cudaMemPoolAttrReleaseThreshold, &thr));
      }
  }
  CUDA_CHECK (cudaStreamCreate (&E->st));
  mpz_inits (E->N, E->R, E->R2, E->Rinv, NULL);
  mpz_set (E->N, N);
  mpz_setbit (E->R, 32 * (size_t) E->n);
  mpz_mod (E->R, E->R, N);
  mpz_mul (E->R2, E->R, E->R);
  mpz_mod (E->R2, E->R2, N);
  mpz_invert (E->Rinv, E->R, N);
  E->np0 = gpu_find_np0 (N);
  std::vector<uint32_t> h (E->n);
  E->d_N = E->d_one = E->d_cv = E->d_raw1 = NULL;
  try
    {
      E->d_N = ed_alloc (E, 1);
      E->d_one = ed_alloc (E, 1);
      gpu_to_limbs (h.data (), E->n, N);
      CUDA_CHECK (cudaMemcpy (E->d_N, h.data (), E->n * 4,
                              cudaMemcpyHostToDevice));
      gpu_to_limbs (h.data (), E->n, E->R);
      CUDA_CHECK (cudaMemcpy (E->d_one, h.data (), E->n * 4,
                              cudaMemcpyHostToDevice));
      E->d_cv = ed_alloc (E, (size_t) C * EC_COUNT);
      E->d_raw1 = ed_alloc (E, 1);
      memset (h.data (), 0, E->n * 4);
      h[0] = 1;
      CUDA_CHECK (cudaMemcpy (E->d_raw1, h.data (), E->n * 4,
                              cudaMemcpyHostToDevice));
    }
  catch (gpu_oom &)
    {
      /* out of memory already (ed_oom_throw): give back what E has, then
         E, and let gpu_eds_stage2 retry with fewer curves */
      ed_release (E);
      gpu_eds_destroy (E);
      throw;
    }
  if (verbose)
    fprintf (stderr, "GPU EDS: %d curves, %u limbs: vector ops %u x %u, "
             "psi_single %u x %u, recurrences %u x %u\n", C, E->n,
             E->fv.tpi, E->n / E->fv.tpi, E->fp.tpi, E->n / E->fp.tpi,
             E->fr.tpi, E->n / E->fr.tpi);
  return E;
}

void
gpu_eds_destroy (gpu_eds *E)
{
  if (E == NULL)
    return;
  for (auto &kv : E->coef)
    ed_free (E, kv.second);
  for (void *x : { (void *) E->d_N, (void *) E->d_one, (void *) E->d_cv,
                   (void *) E->d_tree, (void *) E->d_ks, (void *) E->d_IF,
                   (void *) E->d_raw1 })
    if (x != NULL)
      ed_free (E, x);
  ed_trim (E);
  if (E->pool)
    CUDA_CHECK (cudaMemPoolDestroy (E->mp));
  /* the profile after the frees, which it times */
  if (edp.on > 0)
    {
      double tot = 0;
      for (int i = 0; i < EP_N; i++)
        tot += edp.ms[i];
      for (int i = 0; i < EP_N; i++)
        if (edp.calls[i] > 0)
          fprintf (stderr, "GPU EDS profile: %-13s %9.2f ms %5.1f%% (%ld)\n",
                   ep_name[i], edp.ms[i], 100 * edp.ms[i] / tot,
                   edp.calls[i]);
      fprintf (stderr, "GPU EDS profile: %.0f psi_single and %.0f "
               "recurrence terms per curve\n", edp.psi_k, edp.rec_t);
      edp.psi_k = edp.rec_t = 0;
      memset (edp.ms, 0, sizeof (edp.ms));
      memset (edp.calls, 0, sizeof (edp.calls));
    }
  if (E->rns != NULL)
    gpu_rns_destroy (E->rns);
  CUDA_CHECK (cudaStreamDestroy (E->st));
  mpz_clears (E->N, E->R, E->R2, E->Rinv, NULL);
  delete E;
}

int
gpu_eds_dead (const gpu_eds *E, int c)
{
  return E->dead[c];
}

int
gpu_eds_setup (gpu_eds *E, mpz_t *x, mpz_t *y, mpz_t *a)
{
  const uint64_t C = E->C;
  ed_upload (E, ed_at (E, E->d_cv, EC_X), x, C, EC_COUNT);
  ed_upload (E, ed_at (E, E->d_cv, EC_Y), y, C, EC_COUNT);
  ed_upload (E, ed_at (E, E->d_cv, EC_A), a, C, EC_COUNT);
  ed_pb (E);
  E->fv.k->setup<<<ed_blk (E->fv.tpi, C), GPU_TPB, 0, E->st>>> (
       E->fv.tpi, C, ed_c (E), E->d_cv);
  CUDA_CHECK (cudaGetLastError ());
  ed_pe (E, EP_SETUP);
  uint32_t *iv = ed_alloc (E, C);
  ed_vop (E, VO_COPY, 1, ed_o (iv, 1, 0),
          ed_o (ed_at (E, E->d_cv, EC_P2), EC_COUNT, 0), ed_o (NULL, 0, 0));
  ed_inv (E, iv, 1);
  ed_vop (E, VO_COPY, 1, ed_o (ed_at (E, E->d_cv, EC_IP2), EC_COUNT, 0),
          ed_o (iv, 1, 0), ed_o (NULL, 0, 0));
  ed_free (E, iv);
  for (auto &kv : E->coef)
    ed_free (E, kv.second);
  E->coef.clear ();
  int nd = 0;
  for (uint64_t c = 0; c < C; c++)
    nd += E->dead[c];
  return nd;
}

void
gpu_eds_get_curve (gpu_eds *E, mpz_t *out)
{
  const size_t m = E->C * EC_COUNT;
  mpz_t *t = (mpz_t *) malloc (m * sizeof (mpz_t));
  for (size_t i = 0; i < m; i++)
    mpz_init (t[i]);
  ed_download (E, t, E->d_cv, EC_COUNT, EC_COUNT);
  for (uint64_t c = 0; c < E->C; c++)
    for (int i = 0; i < 6; i++)
      mpz_set (out[c * 6 + i], t[c * EC_COUNT + EC_B + i]);
  for (size_t i = 0; i < m; i++)
    mpz_clear (t[i]);
  free (t);
}

void
gpu_eds_psi (gpu_eds *E, const int64_t *k, int nk, mpz_t *out)
{
  uint32_t *o = ed_alloc (E, E->C * nk);
  ed_psi (E, std::vector<int64_t> (k, k + nk), ed_o (o, nk, 1));
  ed_download (E, out, o, nk, nk);
  ed_free (E, o);
}

int
gpu_eds_prog (gpu_eds *E, int64_t e, int64_t step, size_t L, mpz_t *out,
              mpz_t *inv)
{
  uint32_t *o = ed_alloc (E, E->C * L), *iv = NULL;
  if (inv != NULL)
    iv = ed_alloc (E, E->C * L);
  int r = ed_prog (E, o, L, iv, L, e, step, L);
  if (r == 0)
    {
      ed_download (E, out, o, L, L);
      if (inv != NULL)
        ed_download (E, inv, iv, L, L);
    }
  ed_free (E, o);
  if (iv != NULL)
    ed_free (E, iv);
  return r;
}

int
gpu_eds_IF (gpu_eds *E, int64_t D, size_t nmax, mpz_t *out)
{
  uint32_t *IF = ed_alloc (E, E->C * nmax);
  int r = ed_IF (E, IF, D, nmax);
  if (r == 0)
    ed_download (E, out, IF, nmax, nmax);
  ed_free (E, IF);
  return r;
}

int
gpu_eds_shift (gpu_eds *E, int64_t D, const mpz_t *T, size_t n1, int64_t v0,
               int64_t w0, size_t M, mpz_t *out)
{
  int r = ed_set_IF (E, D, n1);
  if (r != 0)
    return r;
  uint32_t *t = ed_alloc (E, E->C * n1), *o = ed_alloc (E, E->C * M);
  ed_upload (E, t, T, E->C * n1);
  r = ed_shift (E, o, M, t, n1, n1, v0, w0, M);
  if (r == 0)
    ed_download (E, out, o, M, M);
  ed_free (E, t);
  ed_free (E, o);
  return r;
}

/* ---- the stage 2 for cudawrapper.c ------------------------------------ */

static uint64_t
ed_pow2_ge (uint64_t x)
{
  uint64_t p = 1;
  while (p < x)
    p <<= 1;
  return p;
}

/* gpu_eds_stage2's plan for N, D, l and CURVES on this GPU: phi, the
   transform length LG of the final shift, the curves per batch CB (0 if
   one curve does not fit the free memory), the free memory FR and the
   estimates CONV (the middle products' batch, reserved twice) and PERC
   (per curve).  Returns false if it cannot run at all (D, the
   size of N, or phi above the longest transform). */
struct ed_fit_t
{
  int64_t phi;
  uint64_t lg, Cb;
  size_t fr;
  double conv, perc;
  int extra;                     /* gpu_rns's EXTRA (blocked final shift) */
};

/* The longest transform for N: 2^ED_RNS_LG or less (gpu_rns_lg_for with
   EXTRA), or GMPECM_EDS_MP_LG (development: blocked middle products at
   small sizes) */
static uint64_t
ed_lcap (const mpz_t N, int extra)
{
  uint64_t l = (uint64_t) 1 << gpu_rns_lg_for (N, ED_RNS_LG, 1, extra);
  const char *ev = getenv ("GMPECM_EDS_MP_LG");
  if (ev != NULL && atoi (ev) >= 2 && ((uint64_t) 1 << atoi (ev)) < l)
    l = (uint64_t) 1 << atoi (ev);
  return l;
}

/* For phi + 2 > the longest transform: the EXTRA for gpu_rns (NBK blocks
   of H terms summed: NBK H <= 2^(K + EXTRA)) and the transform length
   *LB it leaves; -1 if none */
static int
ed_blk_extra (const mpz_t N, int64_t phi, uint64_t *lb)
{
  for (int e = 0; e < 16; e++)
    {
      const int K = gpu_rns_lg_for (N, ED_RNS_LG, 1, e);
      const uint64_t l = ed_lcap (N, e);
      if (l < 4)
        return -1;
      const ed_blk_t bk = ed_blocks ((uint64_t) phi, __builtin_ctzll (l));
      if (bk.nbk * bk.h <= ((uint64_t) 1 << (K + e)))
        {
          *lb = l;
          return e;
        }
    }
  return -1;
}

static bool
ed_fit (ed_fit_t *F, const mpz_t N, int64_t D, unsigned long l,
        uint64_t curves)
{
  ed_summand sm[64];
  if (curves == 0 || ed_summands (D, sm) < 0)
    return false;
  int64_t phi = 1;
  {
    int64_t d = D / 2;
    for (int64_t q = 3; d > 1; q += 2)
      if (d % q == 0)
        {
          phi *= q - 1;
          d /= q;
        }
  }
  uint32_t need = (uint32_t) ((mpz_sizeinbase (N, 2) + 4 + 31) / 32), tpi, L;
  if (!ed_shape (need, &tpi, &L))
    return false;
  /* the transform length of the final shift: L (the CPU plan's, or
     GMPECM_EDS_L), a power of 2 > phi, at most 2^ED_RNS_LG (less if N has
     too few primes for it, as gpu_rns_create picks them); if phi + 2 is
     longer, the longest, blocked (ed_bmp) */
  uint64_t lmin = ed_pow2_ge ((uint64_t) phi + 2);
  uint64_t lmax = ed_lcap (N, 0);
  int extra = 0;
  const bool blk = lmin > lmax;
  if (blk)
    {
      extra = ed_blk_extra (N, phi, &lmax);
      if (extra < 0)
        return false;
      lmin = lmax;
    }
  uint64_t lg_ = ed_pow2_ge (l > 0 ? l : 4 * lmin);
  {
    const char *ev = getenv ("GMPECM_EDS_L");        /* development */
    if (ev != NULL && atol (ev) > 0)
      lg_ = ed_pow2_ge ((uint64_t) atol (ev));
  }
  lg_ = std::min (lg_, lmax);
  lg_ = std::max (lg_, lmin);
  /* curves per batch from the free memory.  Numbers per curve: the
     final shift's peak is its progression, 6 W + 2 phi with the window W
     = Mb + 2 phi - 1 <= l + phi (A and IA, and the progression's num, den,
     num den and its inversion tree), plus u's transforms (P l words); the
     build's last shifts stay below 18 phi.  Measured on a T4 (job 522936)
     within 3% from 300 to 8000 bits, phi 480 to 48384, l 2^11 to 2^17.
     The middle products take up to GMPECM_EDS_CONV_MB (at least one
     curve's) at a time, and gpu_rns keeps up to as much again as scratch
     between them. */
  const double nb = 4.0 * tpi * L;
  const double NLw = (double) ((mpz_sizeinbase (N, 2) + 4 + 31) / 32);
  const double Pe = (64.0 * NLw + 64.0 + extra) / 30.0 + 2.0;
  size_t fr, tot;
  CUDA_CHECK (cudaMemGetInfo (&fr, &tot));
  const char *ev = getenv ("GMPECM_EDS_CONV_MB");
  const double conv = (ev != NULL ? atof (ev) : ED_CONV_MB) * 1048576.0;
  uint64_t Cb = 0;
  double perc = 0;
  double mp1 = 0;
  for (;;)
    {
      const double lf = (double) lg_;
      /* blocked: NBK u transforms kept, the window ring, blocks of about
         phi giant steps (window W = Mmax + 2 phi + pad) */
      double nbk = 1, W = lf + phi;
      mp1 = 4.0 * (2.0 * Pe + 3.0 * NLw) * lf;
      const bool bl = ed_blocked ((uint64_t) phi, lg_);
      if (bl)
        {
          const ed_blk_t bk = ed_blocks ((uint64_t) phi, __builtin_ctzll (lg_));
          const double Mm = (double) (bk.nbk * bk.h * ed_bmul ());
          nbk = (double) bk.nbk;
          W = Mm + 2.0 * phi + (double) bk.pad;
          mp1 = 4.0 * ((nbk + 1.0) * Pe * lf
                       + NLw * (2.0 * Mm + phi + (double) bk.pad));
        }
      const double avail = 0.85 * (double) fr - 2.0 * std::max (conv, mp1)
                           - 256.0 * 1048576.0;
      perc = nb * std::max (18.0 * phi, 6.0 * W + 2.0 * phi)
             + 4.0 * Pe * lf * nbk + nb * EC_COUNT;
      Cb = avail > perc ? (uint64_t) (avail / perc) : 0;
      if (bl || Cb >= curves || lg_ <= std::max (lmin, ed_pow2_ge (2 * phi)))
        break;
      lg_ >>= 1;
    }
  {
    const char *ev2 = getenv ("GMPECM_EDS_BATCH");   /* development */
    if (ev2 != NULL && atol (ev2) > 0)
      Cb = std::min (Cb > 0 ? Cb : (uint64_t) curves, (uint64_t) atol (ev2));
  }
  F->phi = phi;
  F->lg = lg_;
  F->Cb = Cb;
  F->fr = fr;
  F->conv = std::max (conv, mp1);
  F->perc = perc;
  F->extra = extra;
  return true;
}

/* the longest final-shift transform for N (no GPU needed): eds_plan's
   LMAX for the GPU */
extern "C" unsigned long
gpu_eds_lmax (const mpz_t N)
{
  unsigned long l = 1UL << gpu_rns_lg_for (N, ED_RNS_LG, 1);
  const char *env = getenv ("GMPECM_EDS_LMAX");  /* for tests: lower it */
  if (env != NULL && strtoul (env, NULL, 0) > 0 && strtoul (env, NULL, 0) < l)
    l = strtoul (env, NULL, 0);
  return l;
}

/* The final shift's transform length for N and PHI when the plan's l is
   the longest (blocked if phi + 2 is longer, where gpu_rns's EXTRA can
   leave a shorter one: ed_fit); 0 if none */
extern "C" unsigned long
gpu_eds_final_lmax (const mpz_t N, int64_t phi)
{
  uint64_t lmax = ed_lcap (N, 0);
  if (ed_pow2_ge ((uint64_t) phi + 2) > lmax
      && ed_blk_extra (N, phi, &lmax) < 0)
    return 0;
  return (unsigned long) lmax;
}

/* Whether gpu_eds_stage2 can run for N, D and l (eds_plan's) with CURVES
   curves on this GPU, in batches of at least min (CURVES, CBMIN) */
extern "C" int
gpu_eds_check (const mpz_t N, int64_t D, unsigned long l, uint32_t curves,
               uint32_t cbmin)
{
  ed_fit_t F;
  return ed_fit (&F, N, D, l, curves)
         && F.Cb >= std::min ((uint64_t) curves, (uint64_t) cbmin)
         && F.Cb > 0;
}

extern "C" int
gpu_eds_stage2 (mpz_t *prod, int *dead, mpz_t *x, mpz_t *y, mpz_t *a,
                const mpz_t N, uint32_t curves, int64_t D, int64_t m0,
                int64_t m1, unsigned long l, float *gputime, int verbose,
                int (*stop_asap) (void))
{
  auto t0 = std::chrono::steady_clock::now ();
  ed_fit_t F;
  if (!ed_fit (&F, N, D, l, curves) || F.Cb == 0)
    return -1;
  const int64_t phi = F.phi;
  const uint64_t lg_ = F.lg;
  const size_t fr = F.fr;
  const double conv = F.conv, perc = F.perc;
  uint64_t Cb = F.Cb;
  Cb = std::min (Cb, (uint64_t) curves);
  if (verbose)
    fprintf (stderr, "GPU EDS stage 2: D = %ld, phi = %ld, giant steps "
             "%ld..%ld, transform length 2^%d%s, %lu curves per batch\n",
             (long) D, (long) phi, (long) m0, (long) m1,
             (int) __builtin_ctzll (lg_),
             ed_blocked ((uint64_t) phi, lg_) ? " (blocked)" : "",
             (unsigned long) Cb);
  int ret = 0;
  gpu_rns *rns = NULL;           /* shared by the batches (same N) */
  ed_memwatch = verbose != 0;
  ed_minfree = fr;
  /* Out of device memory in a batch (ed_fit's estimate too low, or memory
     taken by another process since it looked): the batch's allocations
     throw gpu_oom instead of exiting.  Its memory is freed, with gpu_rns's
     scratch, and the same curves are rerun in smaller batches (3/4 of the
     curves, at least one fewer); below one curve, -1 (the CPU takes the
     stage 2).  The products do not depend on the batch size. */
  ed_oom_throw = true;
  gpu_rns_oom_throw (1);
  {
    const char *ev = getenv ("GMPECM_EDS_OOM_AT");   /* development */
    ed_oom_at = ev != NULL ? atol (ev) : 0;
  }
  for (uint64_t c0 = 0; c0 < curves && ret == 0; )
    {
      if (stop_asap != NULL && stop_asap ())
        {
          ret = 2;
          break;
        }
      const uint64_t Cg = std::min (Cb, (uint64_t) curves - c0);
      /* profile: the batch's time outside the timed kinds of work */
      double pms = 0;
      for (int i = 0; i < EP_N; i++)
        pms += edp.ms[i];
      auto tb = std::chrono::steady_clock::now ();
      gpu_eds *E = NULL;
      bool oom = false;
      try
        {
          E = gpu_eds_create (N, (int) Cg, verbose && c0 == 0);
          if (E == NULL)
            {
              ret = -1;
              break;
            }
          E->rns = rns;
          rns = NULL;            /* E's until the batch is done */
          E->rns_extra = F.extra;
          E->stop = stop_asap;
          uint64_t lb = lg_;
          if (lb > ((uint64_t) 1 << gpu_rns_lg (ed_rns (E))))
            lb = (uint64_t) 1 << gpu_rns_lg (ed_rns (E));
          if (lb < 4)
            ret = -1;
          else
            {
              gpu_eds_setup (E, x + c0, y + c0, a + c0);
              uint32_t *acc = ed_alloc (E, Cg);
              ret = ed_stage2 (E, D, m0, m1, lb, acc);
              if (ret == 0)
                ed_download (E, prod + c0, acc, 1, 1);
              for (uint64_t c = 0; c < Cg; c++)
                dead[c0 + c] = E->dead[c];
              ed_free (E, acc);
            }
        }
      catch (gpu_oom &)
        {
          oom = true;
        }
      if (oom)
        {
          /* E is NULL if gpu_eds_create gave up (it freed itself); else
             free everything the batch held, gpu_rns (its scratch) too:
             the next batch makes a new one */
          if (E != NULL)
            {
              if (E->rns != NULL)
                gpu_rns_destroy (E->rns);
              E->rns = NULL;
              ed_release (E);
              gpu_eds_destroy (E);
            }
          if (rns != NULL)
            gpu_rns_destroy (rns);
          rns = NULL;
          /* dead[] of these curves is written only by a batch that
             finishes; the profile keeps the failed batch's time.  The
             message is printed whatever the verbosity: the run is slower
             from here on, and another process may be using the GPU. */
          if (Cg <= 1)
            {
              fprintf (stderr, "GPU EDS stage 2: out of device memory "
                       "with one curve per batch\n");
              ret = -1;
              break;
            }
          Cb = Cg - std::max ((uint64_t) 1, Cg / 4);
          fprintf (stderr, "GPU EDS stage 2: out of device memory with %lu "
                   "curves per batch, retrying with %lu\n",
                   (unsigned long) Cg, (unsigned long) Cb);
          continue;
        }
      if (edp.on > 0)
        {
          CUDA_CHECK (cudaStreamSynchronize (E->st));
          double now = 0;
          for (int i = 0; i < EP_N; i++)
            now += edp.ms[i];
          edp.ms[EP_OTHER] += std::chrono::duration<double, std::milli> (
              std::chrono::steady_clock::now () - tb).count () - (now - pms);
          edp.calls[EP_OTHER]++;
        }
      rns = E->rns;
      E->rns = NULL;
      gpu_eds_destroy (E);
      c0 += Cg;
    }
  ed_oom_throw = false;
  ed_oom_at = 0;
  gpu_rns_oom_throw (0);
  if (rns != NULL)
    gpu_rns_destroy (rns);
  if (verbose)
    fprintf (stderr, "GPU EDS stage 2: device memory %.0f MB free, %.0f MB "
             "estimated for a batch, %.0f MB used at most\n",
             fr / 1048576.0, (2.0 * conv + (double) Cb * perc) / 1048576.0,
             (double) (fr - ed_minfree) / 1048576.0);
  ed_memwatch = false;
  if (gputime != NULL)
    *gputime = (float) std::chrono::duration<double, std::milli> (
        std::chrono::steady_clock::now () - t0).count ();
  return ret;
}
