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
#include <vector>
#include <map>

#include <cuda.h>
#include "cudacommon.h"
#include "gpu_common.cuh"
#include "gpu_mont.cuh"

/* kernels for L up to this */
#ifndef GPU_EDS_MAX_L
#define GPU_EDS_MAX_L 8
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
};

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
template<int L, class G>
struct ed_ar {
  const G &g;
  uint32_t N[L], N2[L], np0;
  GM_DEV ed_ar (const G &gg, const ed_cst &c, uint32_t off) : g (gg)
  {
#pragma unroll
    for (int k = 0; k < L; k++)
      N[k] = c.N[off + k];
    gm_dbl<L, false> (g, N2, N);
    np0 = c.np0;
  }
  GM_DEV void mul (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L])
  {
    gm_mul<L, false> (g, r, a, b, N, np0);
  }
  GM_DEV void sqr (uint32_t (&r)[L], const uint32_t (&a)[L])
  {
    gm_sqr<L, false> (g, r, a, N, np0);
  }
  GM_DEV void add (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L])
  {
    gm_add<L, false> (g, r, a, b);
    gm_sub<L, false> (g, r, r, N2, N2);
  }
  GM_DEV void sub (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L])
  {
    gm_sub<L, false> (g, r, a, b, N2);
  }
  GM_DEV void neg (uint32_t (&r)[L], const uint32_t (&a)[L])
  {
    uint32_t z[L];
    ed_zero<L> (z);
    gm_sub<L, false> (g, r, z, a, N2);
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
template<int L>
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
  ed_ar<L, gm_group> m (g, c, off);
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
template<int L, class G, int BASE>
GM_DEV void
ed_lstep (ed_ar<L, G> &m, uint32_t (&blk)[8][L], uint32_t (&sq)[8][L],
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
template<int L>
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
  ed_ar<L, gm_group> m (g, c, off);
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
      for (int bit = top - 1; bit >= 0; bit--)
        {
#pragma unroll
          for (int i = 0; i < 8; i++)
            m.sqr (sq[i], blk[i]);
          if ((un >> bit) & 1)
            ed_lstep<L, gm_group, -2> (m, blk, sq, nb, ip2);
          else
            ed_lstep<L, gm_group, -3> (m, blk, sq, nb, ip2);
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
    ed_st<L> (out.p, r, ci * out.sc + j * out.se, n, off);
}

/* Projective recurrence (prog_proj): numerators into OUT (terms 0..3 in
   place, the starts), denominators into DEN (terms 4 .. LEN-1; terms 0..3
   have denominator 1), with A = AB[2c], B = AB[2c + 1]:
     s_i = (A s_{i-1} s_{i-3} - B s_{i-2}^2) / s_{i-4}. */
template<int L>
__global__ void
ed_rec_kernel (uint32_t tpi, uint64_t C, uint64_t len, ed_cst c,
               ed_opd out, ed_opd den, const uint32_t * __restrict__ AB)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g);
  const bool live = inst < C;
  const uint64_t ci = live ? inst : C - 1;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group> m (g, c, off);
  uint32_t n0[L], n1[L], n2[L], n3[L], d0[L], d1[L], d2[L], d3[L];
  uint32_t A[L], B[L], X[L], Y[L], t0[L], t2[L], t3[L];
  const uint64_t ob = ci * out.sc, db = ci * den.sc;
  ed_ld<L> (A, AB, 2 * ci, n, off);
  ed_ld<L> (B, AB, 2 * ci + 1, n, off);
  ed_ld<L> (n0, out.p, ob, n, off);
  ed_ld<L> (n1, out.p, ob + out.se, n, off);
  ed_ld<L> (n2, out.p, ob + 2 * out.se, n, off);
  ed_ld<L> (n3, out.p, ob + 3 * out.se, n, off);
  ed_ld<L> (d0, c.one, 0, n, off);
  ed_cp<L> (d1, d0);
  ed_cp<L> (d2, d0);
  ed_cp<L> (d3, d0);
  for (uint64_t i = 4; i < len; i++)
    {
      m.mul (X, n3, n1);
      m.mul (Y, d3, d1);
      m.sqr (t2, d2);
      m.sqr (t3, n2);
      m.mul (t0, X, A);
      m.mul (t0, t0, t2);
      m.mul (t3, t3, B);
      m.mul (t3, t3, Y);
      m.sub (t0, t0, t3);
      m.mul (t0, t0, d0);              /* numerator */
      m.mul (Y, Y, t2);
      m.mul (Y, Y, n0);                /* denominator */
      if (live)
        {
          ed_st<L> (out.p, t0, ob + i * out.se, n, off);
          ed_st<L> (den.p, Y, db + i * den.se, n, off);
        }
      ed_cp<L> (n0, n1);
      ed_cp<L> (n1, n2);
      ed_cp<L> (n2, n3);
      ed_cp<L> (n3, t0);
      ed_cp<L> (d0, d1);
      ed_cp<L> (d1, d2);
      ed_cp<L> (d2, d3);
      ed_cp<L> (d3, Y);
    }
}

/* elementwise over C curves x LEN elements (COUNT = C LEN):
   VO_COPY r = a, VO_MUL r = a b, VO_SQR r = a^2, VO_SET1 r = 1,
   VO_NEG r = -a */
template<int L>
__global__ void
ed_vop_kernel (uint32_t tpi, int mode, uint64_t count, uint64_t len,
               ed_cst c, ed_opd r, ed_opd a, ed_opd b)
{
  gm_group g;
  g.init (tpi);
  const uint64_t inst = ED_INST (g);
  const bool live = inst < count;
  const uint64_t t = live ? inst : count - 1;
  const uint64_t ci = t / len, i = t % len;
  const uint32_t n = c.n, off = g.lane * L;
  ed_ar<L, gm_group> m (g, c, off);
  uint32_t x[L], y[L];
  if (mode == VO_SET1)
    ed_ld<L> (x, c.one, 0, n, off);
  else
    ed_ld<L> (x, a.p, ci * a.sc + i * a.se, n, off);
  if (mode == VO_MUL)
    {
      ed_ld<L> (y, b.p, ci * b.sc + i * b.se, n, off);
      m.mul (x, x, y);
    }
  else if (mode == VO_SQR)
    m.sqr (x, x);
  else if (mode == VO_NEG)
    m.neg (x, x);
  if (live)
    ed_st<L> (r.p, x, ci * r.sc + i * r.se, n, off);
}

/* product tree levels (contiguous numbers):
   TR_UP:   OUT[i] = A[2i] A[2i+1] (A[2i] if 2i+1 = NA), i < COUNT;
   TR_DOWN: A holds the inverses of the COUNT parents of the NA numbers of
            B, which are replaced by their inverses. */
template<int L>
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
  ed_ar<L, gm_group> m (g, c, off);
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
template<int L>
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
  ed_ar<L, gm_group> m (g, c, off);
  uint32_t acc[L], x[L];
  ed_ld<L> (acc, v.p, ci * v.sc, n, off);
  for (uint64_t i = 1; i < len; i++)
    {
      ed_ld<L> (x, v.p, ci * v.sc + i * v.se, n, off);
      m.mul (acc, acc, x);
      if (live)
        ed_st<L> (v.p, acc, ci * v.sc + i * v.se, n, off);
    }
}

/* ---- kernel table ------------------------------------------------------ */

struct ed_kset {
  decltype (&ed_setup_kernel<1>) setup;
  decltype (&ed_psi_kernel<1>) psi;
  decltype (&ed_rec_kernel<1>) rec;
  decltype (&ed_vop_kernel<1>) vop;
  decltype (&ed_tree_kernel<1>) tree;
  decltype (&ed_prefix_kernel<1>) prefix;
};

static const uint32_t ed_Ls[] = { 1, 2, 3, 4, 5, 6, 8 };

template<int L>
static void
ed_put (ed_kset *t)
{
  if constexpr (L <= GPU_EDS_MAX_L)
    {
      t[L].setup = ed_setup_kernel<L>;
      t[L].psi = ed_psi_kernel<L>;
      t[L].rec = ed_rec_kernel<L>;
      t[L].vop = ed_vop_kernel<L>;
      t[L].tree = ed_tree_kernel<L>;
      t[L].prefix = ed_prefix_kernel<L>;
    }
}

static const ed_kset *
ed_kset_for (uint32_t tpi, uint32_t L)
{
  static ed_kset t[9];
  static bool init = false;
  if (!init)
    {
      memset (t, 0, sizeof (t));
      ed_put<1> (t);
      ed_put<2> (t);
      ed_put<3> (t);
      ed_put<4> (t);
      ed_put<5> (t);
      ed_put<6> (t);
      ed_put<8> (t);
      init = true;
    }
  if (L < 1 || L > 8 || t[L].setup == NULL || tpi < 2 || tpi > 32
      || (tpi & (tpi - 1)) != 0)
    return NULL;
  return &t[L];
}

/* the fewest limbs TPI L >= NEED, then the fewest limbs per thread */
static bool
ed_shape (uint32_t need, uint32_t *tpi, uint32_t *L)
{
  uint32_t best = 0;
  for (uint32_t l : ed_Ls)
    for (uint32_t t = 2; t <= 32; t *= 2)
      if (l * t >= need && ed_kset_for (t, l) != NULL
          && (best == 0 || l * t < best || (l * t == best && l < *L)))
        {
          best = l * t;
          *tpi = t;
          *L = l;
        }
  return best != 0;
}

/* ---- host side --------------------------------------------------------- */

struct gpu_eds {
  mpz_t N, R, R2, Rinv;
  uint32_t n, tpi, L, np0;
  uint64_t C;
  int verbose;
  const ed_kset *k;
  uint32_t *d_N, *d_one, *d_cv;
  uint32_t *d_tree;
  size_t tree_cap;               /* numbers */
  int64_t *d_ks;
  size_t ks_cap;
  std::vector<int> dead;
  std::map<int64_t, uint32_t *> coef;   /* step -> A, B of every curve */
  cudaStream_t st;
};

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
  return o;
}

static uint32_t *
ed_alloc (const gpu_eds *E, size_t numbers)
{
  uint32_t *p;
  CUDA_CHECK (cudaMalloc (&p, (numbers ? numbers : 1) * E->n * 4));
  return p;
}

static uint32_t
ed_blocks (const gpu_eds *E, uint64_t count)
{
  return (uint32_t) ((count * E->tpi + GPU_TPB - 1) / GPU_TPB);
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
        ed_opd b, uint64_t C = 0)
{
  if (C == 0)
    C = E->C;
  uint64_t count = C * len;
  if (count == 0)
    return;
  E->k->vop<<<ed_blocks (E, count), GPU_TPB, 0, E->st>>> (
      E->tpi, mode, count, len, ed_c (E), r, a, b);
  CUDA_CHECK (cudaGetLastError ());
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
        CUDA_CHECK (cudaFree (E->d_ks));
      E->ks_cap = ks.size () * 2;
      CUDA_CHECK (cudaMalloc (&E->d_ks, E->ks_cap * sizeof (int64_t)));
    }
  CUDA_CHECK (cudaMemcpyAsync (E->d_ks, ks.data (),
                               ks.size () * sizeof (int64_t),
                               cudaMemcpyHostToDevice, E->st));
  uint64_t w = 32 / E->tpi, Cp = (E->C + w - 1) / w * w;
  uint64_t count = Cp * ks.size ();
  E->k->psi<<<ed_blocks (E, count), GPU_TPB, 0, E->st>>> (
      E->tpi, E->C, Cp, ks.size (), E->d_ks, ed_c (E), E->d_cv, out);
  CUDA_CHECK (cudaGetLastError ());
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
  if (M > E->tree_cap)
    {
      if (E->d_tree != NULL)
        CUDA_CHECK (cudaFree (E->d_tree));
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
          E->k->tree<<<ed_blocks (E, c), GPU_TPB, 0, E->st>>> (
              E->tpi, TR_UP, c, lev.back (), cnts.back (), NULL, p, ed_c (E));
          CUDA_CHECK (cudaGetLastError ());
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
      if (mpz_invert (t, v, E->N))
        {
          /* inverse of v / R in Montgomery form: R^2 / v */
          mpz_mul (t, t, E->R2);
          mpz_mod (t, t, E->N);
          gpu_to_limbs (h.data (), n, t);
          CUDA_CHECK (cudaMemcpyAsync (lev.back (), h.data (), n * 4,
                                       cudaMemcpyHostToDevice, E->st));
          for (size_t l = lev.size () - 1; l > 0; l--)
            {
              E->k->tree<<<ed_blocks (E, cnts[l]), GPU_TPB, 0, E->st>>> (
                  E->tpi, TR_DOWN, cnts[l], lev[l], cnts[l - 1], lev[l - 1],
                  NULL, ed_c (E));
              CUDA_CHECK (cudaGetLastError ());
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
             has a factor in common with R, or something is wrong */
          fprintf (stderr, "GPU EDS: inversion failed with no culprit\n");
          abort ();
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
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  CUDA_CHECK (cudaFree (tmp));
  CUDA_CHECK (cudaFree (iv));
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
          CUDA_CHECK (cudaStreamSynchronize (E->st));
          CUDA_CHECK (cudaFree (T));
        }
      return 0;
    }
  uint32_t *AB = ed_coef (E, step);
  ed_psi (E, { e, e + step, e + 2 * step, e + 3 * step }, ed_o (out, osc, 1));
  uint32_t *den = ed_alloc (E, C * len);
  ed_vop (E, VO_SET1, 4, ed_o (den, len, 1), ed_o (NULL, 0, 0),
          ed_o (NULL, 0, 0));
  E->k->rec<<<ed_blocks (E, C), GPU_TPB, 0, E->st>>> (
      E->tpi, C, len, ed_c (E), ed_o (out, osc, 1), ed_o (den, len, 1), AB);
  CUDA_CHECK (cudaGetLastError ());
  /* one inversion: denominators 4.., and the numerators if INV */
  const uint64_t nd = len - 4, cnt = nd + (inv != NULL ? len : 0);
  uint32_t *T = ed_alloc (E, C * cnt);
  ed_vop (E, VO_COPY, nd, ed_o (T, cnt, 1), ed_o (ed_at (E, den, 4), len, 1),
          ed_o (NULL, 0, 0));
  if (inv != NULL)
    ed_vop (E, VO_COPY, len, ed_o (ed_at (E, T, nd), cnt, 1),
            ed_o (out, osc, 1), ed_o (NULL, 0, 0));
  ed_inv (E, T, cnt);
  /* s = num / den; 1/s = den / num */
  ed_vop (E, VO_MUL, nd, ed_o (ed_at (E, out, 4), osc, 1),
          ed_o (ed_at (E, out, 4), osc, 1), ed_o (T, cnt, 1));
  if (inv != NULL)
    ed_vop (E, VO_MUL, len, ed_o (inv, isc, 1), ed_o (ed_at (E, T, nd), cnt, 1),
            ed_o (den, len, 1));
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  CUDA_CHECK (cudaFree (T));
  CUDA_CHECK (cudaFree (den));
  return 0;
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
      E->k->prefix<<<ed_blocks (E, C), GPU_TPB, 0, E->st>>> (
          E->tpi, C, nmax, ed_c (E), ed_o (IF, nmax, 1));
      CUDA_CHECK (cudaGetLastError ());
    }
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  CUDA_CHECK (cudaFree (seq));
  return r;
}

/* ---- API --------------------------------------------------------------- */

gpu_eds *
gpu_eds_create (const mpz_t N, int C, int verbose, uint32_t tpi, uint32_t L)
{
  uint32_t need = (uint32_t) ((mpz_sizeinbase (N, 2) + 4 + 31) / 32);
  if (tpi == 0 || L == 0 || ed_kset_for (tpi, L) == NULL || tpi * L < need)
    if (!ed_shape (need, &tpi, &L))
      return NULL;
  gpu_eds *E = new gpu_eds;
  E->tpi = tpi;
  E->L = L;
  E->n = tpi * L;
  E->C = (uint64_t) C;
  E->verbose = verbose;
  E->k = ed_kset_for (tpi, L);
  E->d_tree = NULL;
  E->tree_cap = 0;
  E->d_ks = NULL;
  E->ks_cap = 0;
  E->dead.assign (C, 0);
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
  E->d_N = ed_alloc (E, 1);
  E->d_one = ed_alloc (E, 1);
  gpu_to_limbs (h.data (), E->n, N);
  CUDA_CHECK (cudaMemcpy (E->d_N, h.data (), E->n * 4,
                          cudaMemcpyHostToDevice));
  gpu_to_limbs (h.data (), E->n, E->R);
  CUDA_CHECK (cudaMemcpy (E->d_one, h.data (), E->n * 4,
                          cudaMemcpyHostToDevice));
  E->d_cv = ed_alloc (E, (size_t) C * EC_COUNT);
  if (verbose)
    fprintf (stderr, "GPU EDS: %d curves, %u x %u limbs\n", C, tpi, L);
  return E;
}

void
gpu_eds_destroy (gpu_eds *E)
{
  if (E == NULL)
    return;
  for (auto &kv : E->coef)
    CUDA_CHECK (cudaFree (kv.second));
  CUDA_CHECK (cudaFree (E->d_N));
  CUDA_CHECK (cudaFree (E->d_one));
  CUDA_CHECK (cudaFree (E->d_cv));
  if (E->d_tree != NULL)
    CUDA_CHECK (cudaFree (E->d_tree));
  if (E->d_ks != NULL)
    CUDA_CHECK (cudaFree (E->d_ks));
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
  E->k->setup<<<ed_blocks (E, C), GPU_TPB, 0, E->st>>> (
      E->tpi, C, ed_c (E), E->d_cv);
  CUDA_CHECK (cudaGetLastError ());
  uint32_t *iv = ed_alloc (E, C);
  ed_vop (E, VO_COPY, 1, ed_o (iv, 1, 0),
          ed_o (ed_at (E, E->d_cv, EC_P2), EC_COUNT, 0), ed_o (NULL, 0, 0));
  ed_inv (E, iv, 1);
  ed_vop (E, VO_COPY, 1, ed_o (ed_at (E, E->d_cv, EC_IP2), EC_COUNT, 0),
          ed_o (iv, 1, 0), ed_o (NULL, 0, 0));
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  CUDA_CHECK (cudaFree (iv));
  for (auto &kv : E->coef)
    CUDA_CHECK (cudaFree (kv.second));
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
  CUDA_CHECK (cudaFree (o));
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
  CUDA_CHECK (cudaFree (o));
  if (iv != NULL)
    CUDA_CHECK (cudaFree (iv));
  return r;
}

int
gpu_eds_IF (gpu_eds *E, int64_t D, size_t nmax, mpz_t *out)
{
  uint32_t *IF = ed_alloc (E, E->C * nmax);
  int r = ed_IF (E, IF, D, nmax);
  if (r == 0)
    ed_download (E, out, IF, nmax, nmax);
  CUDA_CHECK (cudaFree (IF));
  return r;
}
