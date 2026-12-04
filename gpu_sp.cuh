/* gpu_sp.cuh: Montgomery arithmetic modulo F = 2^nb - 1 or 2^nb + 1 for the
   special-form Edwards stage 1 (inputs N dividing F; gpu_edw_kernel.cuh,
   gpu_edw.cu).  Solo (one thread per number), L limbs, any L >= 2 (even
   and odd), nb a run-time value.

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

/* "Separated" special-modulus Montgomery product (research track T7,
 * "sps"; PERF_LOG.md entry H).  R = 2^(32 L) as in gpu_mont.cuh, and
 * s = 32 L - nb spare bits, 4 <= s <= 35 for 2^nb - 1 and 5 <= s <= 36
 * for 2^nb + 1 (R >= 16 F, the lazy rule of gpu_mont.cuh with N replaced
 * by F).  A product is the full 2L-limb product S = S_hi R + S_lo
 * (schoolbook, even/odd accumulators: every multiply is one aligned
 * IMAD.WIDE, for odd L too, since there is no row-by-row shift; from
 * L = 24 one Karatsuba level, gpu_sp_kara) followed by a closed-form
 * Montgomery quotient, with no multiply:
 *
 *   d = S_lo mod 2^s,   field = S_lo >> nb  (the top s bits of S_lo)
 *
 *   F = 2^nb - 1:  t = field + d, kappa = t >> s (the carry);
 *                  Q = S_lo with its top field replaced by t mod 2^s
 *                    = (S_lo + d 2^nb) mod R  (= -S F^-1 mod R)
 *                  Y = S_hi + kappa + (Q >> s)          = (S + Q F) / R
 *   F = 2^nb + 1:  t = field - d, beta = the borrow;
 *                  Q = S_lo with its top field replaced by t mod 2^s
 *                    = (S_lo - d 2^nb) mod R  (= +S F^-1 mod R)
 *                  Y = S_hi - beta - (Q >> s) + F       = (S - Q F) / R + F
 *
 * (both from Q F = Q 2^nb -/+ Q and Q mod 2^s = d; s <= nb).  For
 * 2^nb - 1, Y is exactly the integer the generic CIOS product gm_mul_eo
 * (modulus F) returns.  For 2^nb + 1 it is too, except when S_lo = 0
 * (Q = 0: Y = S_hi + F instead of S_hi); in every case
 * 0 < Y <= S / R + F, so a product of inputs whose product is below
 * 16 F^2 <= R F is below 2F: the bounds of gpu_mont.cuh (and
 * gpu_dev/edw_bounds.py) hold with N replaced by F.
 *
 * Instructions: the + F of the 2^nb + 1 case costs nothing: "- (Q >> s) +
 * 2^nb" is the subtraction of (Q >> s) with the bits above nb set (filled
 * in by the funnel shift of the top limb), and the + 1 is added to the
 * product as R (the schoolbook product's accumulator starts at 1 at limb
 * L; after a Karatsuba product, sp_add_R adds it, rippling the carry
 * only when there is one).  So
 * both cases are L funnel shifts and one L-limb addition (subtraction)
 * chain, plus ~8 instructions for d, field and kappa / beta.
 *
 * Run-time parameters (warp-uniform, packed into one word, gpu_sp_word):
 * s in bits 0..5 (the bit offset r = s mod 32 and the word offset
 * ws = s / 32 in {0, 1}: the fold limb of 2^nb is L - 1 for ws = 0, L - 2
 * for ws = 1).  ws is a template parameter (WS), so a kernel exists for
 * each sign and each ws; the bit offset r is the run-time value.  (ws at
 * run time measured 3-8 % slower at L 16-22: one select per limb, or a
 * branch; PERF_LOG H.)  The modulus itself is never read: F, 2F, 4F are
 * only needed by the additions and subtractions of the curve formulas,
 * which are those of gpu_mont.cuh. */

#ifndef _GPU_SP_CUH
#define _GPU_SP_CUH 1

#include "gpu_mont.cuh"

/* the run-time word of F = 2^nb + sgn, R = 2^(32 L): s = 32 L - nb (the
   kernels' np0 argument; the sign is the kernel's template parameter) */
static inline uint32_t
gpu_sp_word (uint32_t nb, int sgn, uint32_t L)
{
  (void) sgn;
  return 32 * L - nb;
}

/* whether the kernels of L take F = 2^nb + sgn: nb >= 32, s = 32 L - nb
   in [4, 35] (2^nb - 1) or [5, 36] (2^nb + 1) */
static inline int
gpu_sp_ok (uint32_t nb, int sgn, uint32_t L)
{
  if (nb < 32 || 32 * L <= nb)
    return 0;
  uint32_t s = 32 * L - nb;
  return sgn < 0 ? (s >= 4 && s <= 35) : (s >= 5 && s <= 36);
}

/* S[0 .. NA+NB) = a[0..NA) b[0..NB) (+ W^BP if BP >= 0): schoolbook rows,
   even/odd accumulators (E[p] at position p for the pairs starting at an
   even p, O[k] at position k + 1 for those starting at an odd p): every
   multiply is one IMAD.WIDE on an aligned register pair.  BP must lie in
   row 0's chains (BP <= NA). */
template<int NA, int NB, int BP>
GM_DEV void sp_mul_sb (uint32_t *S, const uint32_t *a, const uint32_t *b)
{
  constexpr int NT = NA + NB;
  uint32_t E[NT + 2], O[NT + 2];
#pragma unroll
  for (int k = 0; k < NT + 2; k++)
    {
      E[k] = 0;
      O[k] = 0;
    }
  if (BP >= 0)
    E[BP] = 1;
#pragma unroll
  for (int i = 0; i < NB; i++)
    {
      {
        int ptop = -1;
#pragma unroll
        for (int j = (i & 1); j < NA; j += 2)
          {
            const int p = i + j;
            E[p] = ptop < 0 ? madlo_cc (a[j], b[i], E[p])
                            : madclo_cc (a[j], b[i], E[p]);
            E[p + 1] = madchi_cc (a[j], b[i], E[p + 1]);
            ptop = p;
          }
        /* the partial sum of rows <= i (bias included) is below
           W^(NA+i+1): the carry goes at most to position NA + i */
        if (ptop >= 0 && ptop + 2 <= NA + i)
          E[ptop + 2] = addc (E[ptop + 2], 0);
      }
      {
        int ptop = -1;
#pragma unroll
        for (int j = 1 - (i & 1); j < NA; j += 2)
          {
            const int p = i + j;
            O[p - 1] = ptop < 0 ? madlo_cc (a[j], b[i], O[p - 1])
                                : madclo_cc (a[j], b[i], O[p - 1]);
            O[p] = madchi_cc (a[j], b[i], O[p]);
            ptop = p;
          }
        if (ptop >= 0 && ptop + 2 <= NA + i)
          O[ptop + 1] = addc (O[ptop + 1], 0);
      }
    }
  S[0] = E[0];
  S[1] = add_cc (E[1], O[0]);
#pragma unroll
  for (int p = 2; p < NT; p++)
    S[p] = p < NT - 1 ? addc_cc (E[p], O[p - 1]) : addc (E[p], O[p - 1]);
}

/* d = |x - y| over N limbs (x: NX limbs, y: NY limbs, zero-extended);
   returns ~0 if x < y, else 0 */
template<int N, int NX, int NY>
GM_DEV uint32_t sp_absdiff (uint32_t *d, const uint32_t *x, const uint32_t *y)
{
#pragma unroll
  for (int k = 0; k < N; k++)
    {
      const uint32_t xv = k < NX ? x[k] : 0u, yv = k < NY ? y[k] : 0u;
      d[k] = k == 0 ? sub_cc (xv, yv) : subc_cc (xv, yv);
    }
  const uint32_t bw = subc (0, 0);
  (void) add_cc (0xffffffffu, bw & 1);
#pragma unroll
  for (int k = 0; k < N; k++)
    d[k] = k < N - 1 ? addc_cc (d[k] ^ bw, 0) : addc (d[k] ^ bw, 0);
  return bw;
}

/* Products and squarings from L = GPU_SP_KARA (default 24) limbs: one
   Karatsuba level, and a "fence" between the product and its reduction: a
   branch the compiler cannot remove (on the run-time word, never taken),
   which ends the basic block, so that ptxas does not interleave the
   reduction with the product.  Measured (gpu_dev/sp_bench.cu, PERF_LOG
   H): at L >= 24 the stage-1 loop has 7L live words besides the product,
   and both together cut the spills and the time (L 32: 2.21 against 2.53
   ns per curve-bit, schoolbook straight-line); below 24 the schoolbook
   product without a fence is faster (L 22: 1.07 against 1.08-1.10). */
#ifndef GPU_SP_KARA
#define GPU_SP_KARA 24
#endif
template<int L>
struct gpu_sp_kara {
  static constexpr bool value = L >= GPU_SP_KARA && L >= 8;
};
#define GPU_SP_FENCE(sw) \
  do { if ((sw) == 0xffffffffu) asm volatile ("trap;"); } while (0)

/* S = a b, one level of Karatsuba (low part h = floor (L/2) limbs, high
   part l = L - h): z0 = a0 b0, z2 = a1 b1, z1 = |a0 - a1| |b1 - b0| (l
   limbs), a0 b1 + a1 b0 = z0 + z2 +- z1 */
template<int L>
GM_DEV void sp_mul_k1 (uint32_t (&S)[2 * L], const uint32_t (&a)[L],
                       const uint32_t (&b)[L])
{
  constexpr int h = L / 2, l = L - h;
  uint32_t da[l], db[l], z1[2 * l];
  const uint32_t sa = sp_absdiff<l, h, l> (da, a, a + h);
  const uint32_t sb = sp_absdiff<l, l, h> (db, b + h, b);
  sp_mul_sb<l, l, -1> (z1, da, db);
  sp_mul_sb<h, h, -1> (S, a, b);
  sp_mul_sb<l, l, -1> (S + 2 * h, a + h, b + h);
  const uint32_t sub = sa ^ sb;          /* ~0: subtract z1 */
  /* m = z0 + z2 +- z1 (>= 0, 2l + 1 limbs) */
  uint32_t m[2 * l + 1];
  m[0] = add_cc (S[0], S[2 * h]);
#pragma unroll
  for (int k = 1; k < 2 * l; k++)
    m[k] = addc_cc (k < 2 * h ? S[k] : 0u, S[2 * h + k]);
  m[2 * l] = addc (0, 0);
  (void) add_cc (0xffffffffu, sub & 1);
#pragma unroll
  for (int k = 0; k < 2 * l; k++)
    m[k] = addc_cc (m[k], z1[k] ^ sub);
  m[2 * l] = addc (m[2 * l], sub);
  /* S += m W^h */
  S[h] = add_cc (S[h], m[0]);
#pragma unroll
  for (int k = 1; k <= 2 * l; k++)
    S[h + k] = h + k < 2 * L - 1 ? addc_cc (S[h + k], m[k])
                                 : addc (S[h + k], m[k]);
#pragma unroll
  for (int p = h + 2 * l + 1; p < 2 * L; p++)
    S[p] = p < 2 * L - 1 ? addc_cc (S[p], 0) : addc (S[p], 0);
}

/* + R (limb L) after a product that could not take it as a bias: the
   carry is rippled only when it occurs (probability 2^-32) */
template<int L>
GM_DEV void sp_add_R (uint32_t (&S)[2 * L])
{
  S[L] += 1;
  if (S[L] == 0)
    {
#pragma unroll
      for (int p = L + 1; p < 2 * L; p++)
        S[p] = p == L + 1 ? add_cc (S[p], 1)
               : p < 2 * L - 1 ? addc_cc (S[p], 0) : addc (S[p], 0);
    }
}

/* S = a b (+ R if BIAS), 2L limbs */
template<int L, bool BIAS>
GM_DEV void sp_mul_full (uint32_t (&S)[2 * L], const uint32_t (&a)[L],
                         const uint32_t (&b)[L])
{
  if constexpr (gpu_sp_kara<L>::value)
    {
      sp_mul_k1<L> (S, a, b);
      if (BIAS)
        sp_add_R<L> (S);
    }
  else
    sp_mul_sb<L, L, BIAS ? L : -1> (S, a, b);
}

/* S = a^2 (+ R if BIAS), a < R/4: off-diagonal products once, doubled,
   plus the diagonal (the bias enters the off-diagonal sum as R / 2) */
template<int L, bool BIAS>
GM_DEV void sp_sqr_sb (uint32_t *S, const uint32_t *a)
{
  constexpr int NT = 2 * L;
  uint32_t E[NT + 2], O[NT + 2];
#pragma unroll
  for (int k = 0; k < NT + 2; k++)
    {
      E[k] = 0;
      O[k] = 0;
    }
  if (BIAS)
    {
      /* position L - 1, inside row 0's chains */
      if (L >= 3)
        E[L - 1] = 0x80000000u;
      else
        O[0] = 0x80000000u;
    }
#pragma unroll
  for (int i = 0; i < L - 1; i++)
    {
      {
        int ptop = -1;
#pragma unroll
        for (int j = i + 2; j < L; j += 2)   /* i + j even */
          {
            const int p = i + j;
            E[p] = ptop < 0 ? madlo_cc (a[j], a[i], E[p])
                            : madclo_cc (a[j], a[i], E[p]);
            E[p + 1] = madchi_cc (a[j], a[i], E[p + 1]);
            ptop = p;
          }
        if (ptop >= 0 && ptop + 2 <= L + i)
          E[ptop + 2] = addc (E[ptop + 2], 0);
      }
      {
        int ptop = -1;
#pragma unroll
        for (int j = i + 1; j < L; j += 2)   /* i + j odd */
          {
            const int p = i + j;
            O[p - 1] = ptop < 0 ? madlo_cc (a[j], a[i], O[p - 1])
                                : madclo_cc (a[j], a[i], O[p - 1]);
            O[p] = madchi_cc (a[j], a[i], O[p]);
            ptop = p;
          }
        if (ptop >= 0 && ptop + 2 <= L + i)
          O[ptop + 1] = addc (O[ptop + 1], 0);
      }
    }
  uint32_t t[NT];
  t[0] = E[0];
  t[1] = add_cc (E[1], O[0]);
#pragma unroll
  for (int p = 2; p < NT; p++)
    t[p] = p < NT - 1 ? addc_cc (E[p], O[p - 1]) : addc (E[p], O[p - 1]);
#pragma unroll
  for (int k = NT - 1; k > 0; k--)
    S[k] = __funnelshift_l (t[k - 1], t[k], 1);
  S[0] = t[0] << 1;
#pragma unroll
  for (int i = 0; i < L; i++)
    {
      S[2 * i] = i == 0 ? madlo_cc (a[i], a[i], S[2 * i])
                        : madclo_cc (a[i], a[i], S[2 * i]);
      S[2 * i + 1] = i == L - 1 ? madchi (a[i], a[i], S[2 * i + 1])
                                : madchi_cc (a[i], a[i], S[2 * i + 1]);
    }
}

/* S = a^2 by one level of Karatsuba (h = floor (L/2), l = L - h):
   a0^2 + a1^2 - (a0 - a1)^2 = 2 a0 a1 */
template<int L>
GM_DEV void sp_sqr_k1 (uint32_t (&S)[2 * L], const uint32_t (&a)[L])
{
  constexpr int h = L / 2, l = L - h;
  uint32_t da[l], z1[2 * l];
  sp_absdiff<l, h, l> (da, a, a + h);
  sp_sqr_sb<l, false> (z1, da);
  sp_sqr_sb<h, false> (S, a);
  sp_sqr_sb<l, false> (S + 2 * h, a + h);
  uint32_t m[2 * l + 1];
  m[0] = add_cc (S[0], S[2 * h]);
#pragma unroll
  for (int k = 1; k < 2 * l; k++)
    m[k] = addc_cc (k < 2 * h ? S[k] : 0u, S[2 * h + k]);
  m[2 * l] = addc (0, 0);
  m[0] = sub_cc (m[0], z1[0]);
#pragma unroll
  for (int k = 1; k < 2 * l; k++)
    m[k] = subc_cc (m[k], z1[k]);
  m[2 * l] = subc (m[2 * l], 0);
  S[h] = add_cc (S[h], m[0]);
#pragma unroll
  for (int k = 1; k <= 2 * l; k++)
    S[h + k] = h + k < 2 * L - 1 ? addc_cc (S[h + k], m[k])
                                 : addc (S[h + k], m[k]);
#pragma unroll
  for (int p = h + 2 * l + 1; p < 2 * L; p++)
    S[p] = p < 2 * L - 1 ? addc_cc (S[p], 0) : addc (S[p], 0);
}

/* S = a^2 (+ R if BIAS), 2L limbs, a < R/4 */
template<int L, bool BIAS>
GM_DEV void sp_sqr_full (uint32_t (&S)[2 * L], const uint32_t (&a)[L])
{
  if constexpr (gpu_sp_kara<L>::value)
    {
      sp_sqr_k1<L> (S, a);
      if (BIAS)
        sp_add_R<L> (S);
    }
  else
    sp_sqr_sb<L, BIAS> (S, a);
}

/* Y = the Montgomery reduction of S modulo F = 2^nb + SGN (formulas at the
   top; for SGN = +1, S must carry the bias R).  sw = gpu_sp_word. */
template<int L, int SGN, int WS>
GM_DEV void sp_redc (uint32_t (&y)[L], const uint32_t (&S)[2 * L],
                     uint32_t sw)
{
  static_assert (L >= 2 && (WS == 0 || WS == 1), "sp_redc: L >= 2, WS 0/1");
  const uint32_t r = sw & 31;      /* s = 32 WS + r */
  const uint32_t fill = SGN < 0 ? 0u : 0xffffffffu;
  /* Qx: Q (L limbs) and the fill above it */
  uint32_t Qx[L + 2];
#pragma unroll
  for (int k = 0; k < L; k++)
    Qx[k] = S[k];
  Qx[L] = fill;
  Qx[L + 1] = fill;
  uint32_t flag;
  if (WS == 0)
    {
      /* s = r in [4, 31]: the field is the top r bits of limb L - 1 */
      const uint32_t d = S[0] & ((1u << r) - 1);
      const uint32_t field = S[L - 1] >> (32 - r);
      uint32_t t;
      if (SGN < 0)
        {
          t = field + d;
          flag = t >> r;              /* kappa */
        }
      else
        {
          t = field - d;
          flag = t >> 31;             /* beta: field, d < 2^31 */
        }
      Qx[L - 1] = __funnelshift_r (S[L - 1] << r, t, r);
    }
  else
    {
      /* s = 32 + r, r in [0, 4]: the field is limb L - 1 and the top r
         bits of limb L - 2; d is limb 0 and the low r bits of limb 1 */
      const uint64_t d = ((uint64_t) (S[1] & ((1u << r) - 1)) << 32) | S[0];
      const uint64_t field = ((uint64_t) S[L - 1] << r)
                             | __funnelshift_l (S[L - 2], 0u, r);
      uint64_t t;
      if (SGN < 0)
        {
          t = field + d;
          flag = (uint32_t) (t >> (32 + r));   /* kappa */
        }
      else
        {
          t = field - d;
          flag = (uint32_t) (t >> 63);         /* beta */
        }
      const uint32_t tl = (uint32_t) t, th = (uint32_t) (t >> 32);
      Qx[L - 2] = __funnelshift_r (S[L - 2] << r, tl, r);
      Qx[L - 1] = __funnelshift_r (tl, th, r);
    }
  /* x_k = (Q >> s) limb k: Qx[k + ws], Qx[k + ws + 1] funnel-shifted by r */
  constexpr int o = WS;
  if (SGN < 0)
    {
      (void) add_cc (0xffffffffu, flag);         /* CC = kappa */
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          const uint32_t x = __funnelshift_r (Qx[k + o], Qx[k + o + 1], r);
          y[k] = k < L - 1 ? addc_cc (S[L + k], x) : addc (S[L + k], x);
        }
    }
  else
    {
      (void) sub_cc (0u, flag);                  /* borrow = beta */
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          const uint32_t x = __funnelshift_r (Qx[k + o], Qx[k + o + 1], r);
          y[k] = k < L - 1 ? subc_cc (S[L + k], x) : subc (S[L + k], x);
        }
    }
}

/* r = a b / R mod F, r = a^2 / R mod F (lazy, as gm_mul / gm_sqr) */
template<int L, int SGN, int WS>
GM_DEV void sp_mul (uint32_t (&r)[L], const uint32_t (&a)[L],
                    const uint32_t (&b)[L], uint32_t sw)
{
  uint32_t S[2 * L];
  sp_mul_full<L, (SGN > 0)> (S, a, b);
  if (gpu_sp_kara<L>::value)
    GPU_SP_FENCE (sw);
  sp_redc<L, SGN, WS> (r, S, sw);
}
template<int L, int SGN, int WS>
GM_DEV void sp_sqr (uint32_t (&r)[L], const uint32_t (&a)[L], uint32_t sw)
{
  uint32_t S[2 * L];
  sp_sqr_full<L, (SGN > 0)> (S, a);
  if (gpu_sp_kara<L>::value)
    GPU_SP_FENCE (sw);
  sp_redc<L, SGN, WS> (r, S, sw);
}

/* arithmetic policies of the Edwards kernels (gpu_edw_kernel.cuh): the
   modulus argument m is the generic one's (unused here), mp0 carries the
   run-time word */
template<int SGN, int WS>
struct gpu_sp_ar {
  static constexpr bool special = true;
  template<int L, bool SOLO, class G>
  GM_DEV static void mul (const G &, uint32_t (&r)[L], const uint32_t (&a)[L],
                          const uint32_t (&b)[L], const uint32_t (&)[L],
                          uint32_t sw)
  {
    static_assert (SOLO, "special-form arithmetic: solo only");
    sp_mul<L, SGN, WS> (r, a, b, sw);
  }
  template<int L, bool SOLO, class G>
  GM_DEV static void sqr (const G &, uint32_t (&r)[L], const uint32_t (&a)[L],
                          const uint32_t (&)[L], uint32_t sw)
  {
    static_assert (SOLO, "special-form arithmetic: solo only");
    sp_sqr<L, SGN, WS> (r, a, sw);
  }
};

#endif /* _GPU_SP_CUH */
