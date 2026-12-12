/* gpu_roots_solo.cuh: the roots' schoolbook kernels with one thread per
   instance (solo, see gpu_roots_sb.cuh), instantiated for a few L in each
   of gpu_roots_solo1.cu .. gpu_roots_solo4.cu (compiled in parallel with
   gpu_roots.cu; registered by gpu_roots_solo.cu).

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

#ifndef _GPU_ROOTS_SOLO_CUH
#define _GPU_ROOTS_SOLO_CUH

#include <string.h>
#include <cuda.h>
#include "cudacommon.h"
#include "gpu_roots_sb.cuh"
#include "gpu_roots_team.cuh"

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_setup_skernel (uint32_t tpi, int mode, uint32_t count,
                  const uint32_t * __restrict__ cst, uint32_t * __restrict__ W,
                  uint32_t K, uint32_t w, uint32_t nw, uint32_t k0,
                  uint32_t k1, uint32_t E, uint32_t nr, uint32_t S,
                  const uint8_t * __restrict__ dig,
                  const uint8_t * __restrict__ sgn,
                  uint32_t * __restrict__ state, uint32_t Ts,
                  const uint32_t * __restrict__ Ng,
                  const uint32_t * __restrict__ oneg, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_setup_body<L> (g, 1, mode, count, cst, W, K, w, nw, k0, k1, E, nr, S,
                    dig, sgn, state, Ts, Ng, oneg, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_step_skernel (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
                 uint32_t * __restrict__ state,
                 const uint32_t * __restrict__ cst,
                 const int32_t * __restrict__ slots, uint64_t base,
                 uint32_t dF, uint32_t it0, uint32_t it1,
                 uint32_t * __restrict__ num, uint32_t * __restrict__ den,
                 const uint32_t * __restrict__ Ng, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_step_body<L> (g, 1, ninst, nr, S, state, cst, slots, base, dF, it0, it1,
                   num, den, Ng, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_vec_skernel (uint32_t tpi, int mode, uint64_t count,
                const uint32_t * __restrict__ a, uint64_t na,
                uint32_t * __restrict__ b, uint32_t * __restrict__ out,
                uint32_t nl, const uint32_t * __restrict__ Ng,
                const uint32_t * __restrict__ oneg, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_vec_body<L> (g, 1, mode, count, a, na, b, out, nl, Ng, oneg, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_tree_skernel (uint32_t tpi, uint64_t count, uint32_t d,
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
rt_mp_skernel (uint32_t tpi, uint64_t count, uint32_t half,
               const uint32_t * __restrict__ tv,
               const uint32_t * __restrict__ tree, uint32_t * __restrict__ out,
               uint32_t nl, const uint32_t * __restrict__ Ng,
               const uint32_t * __restrict__ R2g, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_mp_body<L> (g, 1, count, half, tv, tree, out, nl, Ng, R2g, np0);
}

/* ---- Z/N levels, solo: lazy sums of products ---------------------------
 *
 * An output of a Z/N tree or evaluation level is a sum of up to D products
 * of plain numbers below 2N.  The solo kernels add the double-length
 * products exactly (rt_zacc, the even/odd layout of gm_mul_eo without its
 * reduction: the low word of the window is retired into T after each
 * row) and reduce once per output: X = REDC (T) = T_hi + REDC (T_lo)
 * (rt_zfold; T = T_hi R + T_lo, R = W^L), then T mod N = X R^2 / R
 * (gm_mul by R^2 mod N).  A sum of up to RT_ZCHUNK = 64 terms below
 * (2N)^2 is below 4 RT_ZCHUNK N^2 < R^2 (16 N < R), and X below N + 1 +
 * 4 RT_ZCHUNK N^2 / R < 17 N + 1, which can pass R (one carry word, then
 * subtractions of 2N); longer sums are reduced chunk by chunk (RT_ZCHUNK
 * in gpu_roots_sb.cuh). */

/* row I of a plain product a * x: for I > 0 (arrays swapped by the
   caller as in gm_eo_row) P' = Q + P[1], Q' = P >> 2 limbs, plus a x, with
   the old P[0] (position I - 1, final) retired into T[I - 1] and its carry
   taken into P'[0] */
template<int L, int I>
GM_DEV void
rt_zrow (uint32_t (&T)[2 * L], uint32_t (&p)[L], uint32_t (&q)[L],
         const uint32_t (&a)[L], uint32_t x)
{
  if (I == 0)
    {
      gm_eo_mad<L, true> (p, a, 0, x);
      gm_eo_mad<L, true> (q, a, 1, x);
    }
  else
    {
      T[I - 1] = add_cc (T[I - 1], q[0]);
      p[0] = addc_cc (p[0], q[1]);
      gm_eo_mad_shift<L> (q, a, x);
      gm_eo_mad<L, false> (p, a, 0, x);
      q[L - 1] = addc (q[L - 1], 0);
    }
}

template<int L, int I>
struct rt_zrows {
  GM_DEV static void run (uint32_t (&T)[2 * L], uint32_t (&p)[L],
                          uint32_t (&q)[L], const uint32_t (&a)[L],
                          const uint32_t * __restrict__ b, uint32_t nl)
  {
    rt_zrow<L, I> (T, p, q, a, I < nl ? b[I] : 0);
    rt_zrow<L, I + 1> (T, q, p, a, I + 1 < nl ? b[I + 1] : 0);
    rt_zrows<L, I + 2>::run (T, p, q, a, b, nl);
  }
};
template<int L>
struct rt_zrows<L, L> {
  GM_DEV static void run (uint32_t (&)[2 * L], uint32_t (&)[L],
                          uint32_t (&)[L], const uint32_t (&)[L],
                          const uint32_t * __restrict__, uint32_t) {}
};

/* T += a b, a in registers, b (NL limbs, zero above) read as needed;
   T + a b < W^(2L) */
template<int L>
GM_DEV void
rt_zacc (uint32_t (&T)[2 * L], const uint32_t (&a)[L],
         const uint32_t * __restrict__ b, uint32_t nl)
{
  uint32_t p[L], q[L];
  rt_zrows<L, 0>::run (T, p, q, a, b, nl);
  /* after row L - 1 (odd): P in q, Q in p; retire P[0], then the window
     Q + P >> 1 (below W^L) into T[L ..] */
  uint32_t r[L];
  T[L - 1] = add_cc (T[L - 1], q[0]);
  r[0] = addc_cc (p[0], q[1]);
#pragma unroll
  for (int k = 1; k < L - 1; k++)
    r[k] = addc_cc (p[k], q[k + 1]);
  r[L - 1] = addc (p[L - 1], 0);
  T[L] = add_cc (T[L], r[0]);
#pragma unroll
  for (int k = 1; k < L - 1; k++)
    T[L + k] = addc_cc (T[L + k], r[k]);
  T[2 * L - 1] = addc (T[2 * L - 1], r[L - 1]);
}

/* reduction-only rows of REDC (T_lo): row I > 0 with the arrays swapped,
   P' = Q + P[1], Q' = P >> 2 limbs, then + q m with q making P'[0] zero */
template<int L, int I>
GM_DEV void
rt_zred (uint32_t (&p)[L], uint32_t (&q)[L], const uint32_t (&m)[L],
         uint32_t mp0)
{
  if (I == 0)
    {
      const uint32_t qm = p[0] * mp0;
      gm_eo_mad<L, true> (q, m, 1, qm);
      gm_eo_mad<L, false> (p, m, 0, qm);
      q[L - 1] = addc (q[L - 1], 0);
    }
  else
    {
      p[0] = add_cc (p[0], q[1]);
      const uint32_t qm = p[0] * mp0;
      gm_eo_mad_shift<L> (q, m, qm);
      gm_eo_mad<L, false> (p, m, 0, qm);
      q[L - 1] = addc (q[L - 1], 0);
    }
}

template<int L, int I>
struct rt_zreds {
  GM_DEV static void run (uint32_t (&p)[L], uint32_t (&q)[L],
                          const uint32_t (&m)[L], uint32_t mp0)
  {
    rt_zred<L, I> (p, q, m, mp0);
    rt_zred<L, I + 1> (q, p, m, mp0);
    rt_zreds<L, I + 2>::run (p, q, m, mp0);
  }
};
template<int L>
struct rt_zreds<L, L> {
  GM_DEV static void run (uint32_t (&)[L], uint32_t (&)[L],
                          const uint32_t (&)[L], uint32_t) {}
};

/* (c, x) <- (c, x) - 2N while (c, x) >= 2N (C: a carry word above x, 0 or
   1; at most ITERS times) */
template<int L>
GM_DEV void
rt_zbelow (uint32_t (&x)[L], uint32_t c, const uint32_t (&N2)[L], int iters)
{
  for (int it = 0; it < iters; it++)
    {
      uint32_t t[L];
      t[0] = sub_cc (x[0], N2[0]);
#pragma unroll
      for (int k = 1; k < L; k++)
        t[k] = subc_cc (x[k], N2[k]);
      const uint32_t borrow = subc (0, 0) & 1;
      if (borrow > c)
        break;
      c -= borrow;
#pragma unroll
      for (int k = 0; k < L; k++)
        x[k] = t[k];
    }
}

/* y (below 2N) += REDC (T) (T < W^(2L), REDC (T) < 17 N + 1), below 2N */
template<int L>
GM_DEV void
rt_zfold (uint32_t (&y)[L], const uint32_t (&T)[2 * L],
          const uint32_t (&N)[L], const uint32_t (&N2)[L], uint32_t np0)
{
  uint32_t p[L], q[L], x[L];
#pragma unroll
  for (int k = 0; k < L; k++)
    p[k] = T[k];
  rt_zreds<L, 0>::run (p, q, N, np0);
  /* L rows (even): P in q, Q in p; X = Q + P >> 1 + T_hi */
  gm_eo_final<L> (x, q, p);
  x[0] = add_cc (x[0], T[L]);
#pragma unroll
  for (int k = 1; k < L - 1; k++)
    x[k] = addc_cc (x[k], T[L + k]);
  x[L - 1] = addc_cc (x[L - 1], T[2 * L - 1]);
  rt_zbelow<L> (x, addc (0, 0), N2, 9);
  y[0] = add_cc (y[0], x[0]);
#pragma unroll
  for (int k = 1; k < L; k++)
    y[k] = addc_cc (y[k], x[k]);
  rt_zbelow<L> (y, 0, N2, 1);
}

/* number I (NL limbs, plain, below 2N) into L limbs */
template<int L>
GM_DEV void
rt_zload (uint32_t (&x)[L], const uint32_t * __restrict__ p, uint32_t nl)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    x[k] = k < (int) nl ? p[k] : 0;
}

/* y += sum_(t = lo .. hi-1) a_t b_(j0 - t) (numbers of NL limbs at A, B),
   lazily (chunks of RT_ZCHUNK terms) */
template<int L>
GM_DEV void
rt_zsum (uint32_t (&y)[L], const uint32_t * __restrict__ A, int64_t astep,
         const uint32_t * __restrict__ B, int64_t bstep, uint32_t terms,
         uint32_t nl, const uint32_t (&N)[L], const uint32_t (&N2)[L],
         uint32_t np0)
{
  for (uint32_t t0 = 0; t0 < terms; t0 += RT_ZCHUNK)
    {
      uint32_t T[2 * L], a[L];
#pragma unroll
      for (int k = 0; k < 2 * L; k++)
        T[k] = 0;
      const uint32_t t1 = min (terms, t0 + RT_ZCHUNK);
      for (uint32_t t = t0; t < t1; t++)
        {
          rt_zload<L> (a, A + t * astep, nl);
          rt_zacc<L> (T, a, B + t * bstep, nl);
        }
      rt_zfold<L> (y, T, N, N2, np0);
    }
}

/* y <- y R^2 / R (y below 2N: the result too) */
template<int L>
GM_DEV void
rt_zfinish (uint32_t (&y)[L], const uint32_t * __restrict__ R2g,
            const uint32_t (&N)[L], const uint32_t (&N2)[L], uint32_t np0)
{
  uint32_t r2[L];
#pragma unroll
  for (int k = 0; k < L; k++)
    r2[k] = R2g[k];
  gm_mul_eo<L> (y, y, r2, N, np0);
}

/* y <- y + x (both below 2N), below 2N */
template<int L>
GM_DEV void
rt_zadd (uint32_t (&y)[L], const uint32_t (&x)[L], const uint32_t (&N2)[L])
{
  y[0] = add_cc (y[0], x[0]);
#pragma unroll
  for (int t = 1; t < L; t++)
    y[t] = addc_cc (y[t], x[t]);
  rt_zbelow<L> (y, 0, N2, 1);
}

/* rt_tree_body (same arguments) with lazy sums, for D <= RT_ZCHUNK: one
   instance for the outputs K and K + D of a pair, instance O = pair D + K
   (as rt_tree_body's lanes: a warp reads one a_t per pair, and
   consecutive b's).  Every instance runs the same D products, a_t b_j
   with j = K - t mod D: C_K is the sum of those with t <= K (S, the sum
   when t reaches K), C_(K+D) the rest (T - S), plus a_K + b_K.  COUNT / 2
   threads. */
template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_tree_lkernel (uint32_t tpi, uint64_t count, uint32_t d,
                 const uint32_t * __restrict__ in, uint32_t * __restrict__ out,
                 uint32_t nl, const uint32_t * __restrict__ Ng,
                 const uint32_t * __restrict__ R2g, uint32_t np0)
{
  const uint64_t inst = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
  if (inst >= count / 2)
    return;
  const rt_mod<L, true> M_ (gm_group (), Ng, 0);
  const uint32_t (&N)[L] = M_.n ();
  const uint32_t (&N2)[L] = M_.n2 ();
  const uint64_t pair = inst / d;
  const uint32_t k = (uint32_t) (inst % d);
  const uint32_t *A = in + pair * 2 * d * nl, *Bp = A + (size_t) d * nl;
  uint32_t *o = out + pair * 2 * d * nl;
  uint32_t T[2 * L], S[2 * L], a[L];
#pragma unroll
  for (int w = 0; w < 2 * L; w++)
    T[w] = 0;
  for (uint32_t t = 0; t < d; t++)
    {
      const uint32_t j = k >= t ? k - t : k + d - t;
      rt_zload<L> (a, A + (size_t) t * nl, nl);
      rt_zacc<L> (T, a, Bp + (size_t) j * nl, nl);
      if (t == k)
#pragma unroll
        for (int w = 0; w < 2 * L; w++)
          S[w] = T[w];
    }
  /* T <- T - S (the sum of the products with t > k) */
  T[0] = sub_cc (T[0], S[0]);
#pragma unroll
  for (int w = 1; w < 2 * L; w++)
    T[w] = subc_cc (T[w], S[w]);
  uint32_t y[L];
#pragma unroll
  for (int w = 0; w < L; w++)
    y[w] = 0;
  rt_zfold<L> (y, S, N, N2, np0);
  rt_zfinish<L> (y, R2g, N, N2, np0);
#pragma unroll
  for (int w = 0; w < L; w++)
    if (w < (int) nl)
      o[(size_t) k * nl + w] = y[w];
#pragma unroll
  for (int w = 0; w < L; w++)
    y[w] = 0;
  if (k + 1 < d)
    {
      rt_zfold<L> (y, T, N, N2, np0);
      rt_zfinish<L> (y, R2g, N, N2, np0);
    }
  rt_zload<L> (a, A + (size_t) k * nl, nl);
  rt_zadd<L> (y, a, N2);
  rt_zload<L> (a, Bp + (size_t) k * nl, nl);
  rt_zadd<L> (y, a, N2);
#pragma unroll
  for (int w = 0; w < L; w++)
    if (w < (int) nl)
      o[(size_t) (k + d) * nl + w] = y[w];
}

/* rt_mp_body (same arguments) with lazy sums */
template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_mp_lkernel (uint32_t tpi, uint64_t count, uint32_t half,
               const uint32_t * __restrict__ tv,
               const uint32_t * __restrict__ tree, uint32_t * __restrict__ out,
               uint32_t nl, const uint32_t * __restrict__ Ng,
               const uint32_t * __restrict__ R2g, uint32_t np0)
{
  const uint64_t o = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= count)
    return;
  const rt_mod<L, true> M_ (gm_group (), Ng, 0);
  const uint32_t (&N)[L] = M_.n ();
  const uint32_t (&N2)[L] = M_.n2 ();
  const uint64_t k = 2 * (uint64_t) half, node = o / k;
  const uint32_t r = (uint32_t) (o % k), i = r % half;
  const uint32_t *T = tv + node * k * nl;
  const uint32_t *child = tree + (node * k + (r < half ? half : 0)) * nl;
  const int64_t s = nl;
  uint32_t y[L], x[L];
#pragma unroll
  for (int t = 0; t < L; t++)
    y[t] = 0;
  rt_zsum<L> (y, child, s, T + (size_t) i * nl, s, half, nl, N, N2, np0);
  rt_zfinish<L> (y, R2g, N, N2, np0);
  rt_zload<L> (x, T + (size_t) (half + i) * nl, nl);
  rt_zadd<L> (y, x, N2);
#pragma unroll
  for (int t = 0; t < L; t++)
    if (t < (int) nl)
      out[o * nl + t] = y[t];
}

template<int L>
static void
rt_solo_put (rt_kset *t)
{
  t[L].setup = rt_setup_skernel<L>;
  t[L].step = rt_step_skernel<L>;
  t[L].vec = rt_vec_skernel<L>;
  t[L].tree = rt_tree_skernel<L>;
  t[L].mp = rt_mp_skernel<L>;
  t[L].ltree = rt_tree_lkernel<L>;
  t[L].lmp = rt_mp_lkernel<L>;
  t[L].tstep = rt_tstep_skernel<L>;
  t[L].step_smem = RT_STAGE_BYTES (L);
  /* two blocks per SM (the registers allow two) need their buffers */
  CUDA_CHECK (cudaFuncSetAttribute (rt_step_skernel<L>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    (int) cudaSharedmemCarveoutMaxShared));
}

/* part P of the solo kernels: their entries into T (RT_SOLO_MAX_L + 1 of
   them) if T, the modulus H (N at 0, 2N at RT_SOLO_MAX_L) into this
   unit's constant memory if H */
#define RT_SOLO_PART(P, ...)                                                 \
  void rt_solo_part##P (rt_kset *t, const uint32_t *h)                      \
  {                                                                         \
    if (t != NULL)                                                          \
      {                                                                     \
        __VA_ARGS__                                                         \
      }                                                                     \
    if (h != NULL)                                                          \
      CUDA_CHECK (cudaMemcpyToSymbol (rt_cN, h,                             \
                                      2 * RT_SOLO_MAX_L * sizeof (uint32_t))); \
  }

#endif /* _GPU_ROOTS_SOLO_CUH */
