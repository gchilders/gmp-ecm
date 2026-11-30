/* gpu_edw_kernel.cuh: GPU stage 1 on twisted Edwards curves (kernels).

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

/* Kernels of gpu_edw.cu (host side and API: gpu_edw.h), instantiated per
 * (L, SOLO) by the gpu_kset_*.cu files, and by gpu_dev/edw_bench.cu.
 *
 * Curves a x^2 + y^2 = 1 + d x^2 y^2 (a = -1 in production; a = 1 is kept
 * for the benchmark) in projective (X : Y : Z) coordinates, plus T = XY/Z
 * when an addition follows.  Arithmetic of gpu_mont.cuh (lazy, R >= 16N,
 * nothing reduced below N in the loop); value bounds: gpu_dev/edw_bounds.py.
 *
 *   doubling   dbl-2008-hwcd, 3M + 4S (+1M for T before an addition)
 *   addition   add-2008-hwcd-3 (a = -1, k = 2d), mixed with an affine
 *              entry (y - x, y + x, 2d x y): 6M; extended entry 7M
 *              (a = 1: add-2008-hwcd, unified, 8M / 7M)
 *
 * Layout ("thread-interleaved"): every number of a thread t of the grid
 * (nthr threads, TPI per curve, the curve's limbs lane * L .. lane * L + L - 1
 * on lane = t % TPI) is stored limb-major: number c, limb k at
 * [(c L + k) nthr + t], so each warp load is coalesced.  Table entry j
 * (3 numbers) of thread t: numbers 3 j .. 3 j + 2 of an array laid out the
 * same way.  All threads of a launch run the same ops (warp-uniform);
 * padding threads repeat real work and their results are ignored. */

#ifndef _GPU_EDW_KERNEL_CUH
#define _GPU_EDW_KERNEL_CUH 1

#include "gpu_common.cuh"
#include "gpu_mont.cuh"
#include "gpu_edw.h"
#include "gpu_kernels.h"   /* gpu_edw_const, gpu_edw_fns */

template<int L, bool SH = false>
GM_DEV void edw_ld (uint32_t (&r)[L], const uint32_t *p, uint32_t stride)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    r[k] = SH ? p[(size_t) k * stride] : __ldg (p + (size_t) k * stride);
}
template<int L>
GM_DEV void edw_st (uint32_t *p, uint32_t stride, const uint32_t (&r)[L])
{
#pragma unroll
  for (int k = 0; k < L; k++)
    p[(size_t) k * stride] = r[k];
}

/* N, 2N, 4N into "registers" (constant-bank operands for SOLO) */
template<int L, bool SOLO, class G>
GM_DEV void edw_consts (const G &g, uint32_t (&N)[L], uint32_t (&N2)[L],
                        uint32_t (&N4)[L], const gpu_edw_const &kc,
                        const uint32_t *Ng)
{
  if (SOLO)
    {
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          N[k] = kc.N[k];
          N2[k] = kc.N2[k];
          N4[k] = kc.N4[k];
        }
    }
  else
    {
#pragma unroll
      for (int k = 0; k < L; k++)
        N[k] = Ng[g.lane * L + k];
      gm_dbl<L, SOLO> (g, N2, N);
      gm_dbl<L, SOLO> (g, N4, N2);
    }
}

/* doubling, dbl-2008-hwcd (= dbl-2008-bbjlp without T): 4S + 3M, + 1M for
   T when WANTT.  For a = -1 the factors F and H are both negated (F' = C -
   G, H' = A + B), which negates all four coordinates: the same point. */
template<int L, bool SOLO, int A, class G>
GM_DEV void edw_dbl (const G &g, uint32_t (&X)[L], uint32_t (&Y)[L],
                     uint32_t (&Z)[L], uint32_t (&T)[L], bool wantT,
                     const uint32_t (&N)[L], const uint32_t (&N2)[L],
                     const uint32_t (&N4)[L], uint32_t np0)
{
  uint32_t a[L], b[L], s[L], z[L];
  gm_sqr<L, SOLO> (g, a, X, N, np0);           /* A = X^2 */
  gm_sqr<L, SOLO> (g, b, Y, N, np0);           /* B = Y^2 */
  gm_add<L, SOLO> (g, s, X, Y);
  gm_sqr<L, SOLO> (g, s, s, N, np0);           /* (X+Y)^2 */
  gm_sqr<L, SOLO> (g, z, Z, N, np0);           /* Z^2 */
  gm_sub<L, SOLO> (g, s, s, a, N2);
  gm_sub<L, SOLO> (g, s, s, b, N2);            /* E = 2XY */
  gm_dbl<L, SOLO> (g, z, z);                   /* C = 2Z^2 */
  if constexpr (A == -1)
    {
      gm_add<L, SOLO> (g, X, a, b);            /* H' = A + B */
      gm_sub<L, SOLO> (g, b, b, a, N2);        /* G = B - A */
      gm_sub<L, SOLO> (g, z, z, b, N2);        /* F' = C - G */
    }
  else
    {
      gm_sub<L, SOLO> (g, X, a, b, N2);        /* H = A - B */
      gm_add<L, SOLO> (g, b, a, b);            /* G = A + B */
      gm_sub<L, SOLO> (g, z, b, z, N4);        /* F = G - C */
    }
  if (wantT)
    gm_mul<L, SOLO> (g, T, s, X, N, np0);      /* T3 = E H */
  gm_mul<L, SOLO> (g, Y, b, X, N, np0);        /* Y3 = G H */
  gm_mul<L, SOLO> (g, X, s, z, N, np0);        /* X3 = E F */
  gm_mul<L, SOLO> (g, Z, z, b, N, np0);        /* Z3 = F G */
}

/* Q += +-P_e, e = table entry of this thread (number c, limb k at
   e[(c L + k) stride]).  a = -1: add-2008-hwcd-3, e = (Y-X, Y+X, 2dT, 2Z)
   or affine (y-x, y+x, 2dxy) with D = 2 Z1; -P swaps e0, e1 and negates C
   (i.e. swaps F and G).  a = 1: add-2008-hwcd (unified), e = (X, Y, dT, Z)
   or (x, y, dxy); -P negates X2 and T2.  T3 only when WANTT3 (table
   build): the main loop always doubles next.  The loaded number is the
   second operand (one limb per row; ptxas streams the loads into the
   rows). */
template<int L, bool SOLO, int A, bool AFF, bool WANTT3, bool SH = false,
         class G>
GM_DEV void edw_add (const G &g, uint32_t (&X)[L], uint32_t (&Y)[L],
                     uint32_t (&Z)[L], uint32_t (&T)[L],
                     const uint32_t *e, uint32_t stride, bool neg,
                     const uint32_t (&N)[L], const uint32_t (&N2)[L],
                     uint32_t np0)
{
  const size_t cs = (size_t) L * stride;
  uint32_t t[L], u[L], v[L];
  if constexpr (A == -1)
    {
      gm_sub<L, SOLO> (g, u, Y, X, N2);        /* Y1 - X1 */
      gm_add<L, SOLO> (g, v, Y, X);            /* Y1 + X1 */
      edw_ld<L, SH> (t, e + (neg ? cs : 0), stride);
      gm_mul<L, SOLO> (g, X, u, t, N, np0);    /* A */
      edw_ld<L, SH> (t, e + (neg ? 0 : cs), stride);
      gm_mul<L, SOLO> (g, Y, v, t, N, np0);    /* B */
      edw_ld<L, SH> (t, e + 2 * cs, stride);
      gm_mul<L, SOLO> (g, u, T, t, N, np0);    /* C */
      if constexpr (AFF)
        gm_dbl<L, SOLO> (g, v, Z);             /* D = 2 Z1 */
      else
        {
          edw_ld<L, SH> (t, e + 3 * cs, stride);
          gm_mul<L, SOLO> (g, v, Z, t, N, np0);  /* D */
        }
      gm_sub<L, SOLO> (g, Z, Y, X, N2);        /* E = B - A */
      gm_add<L, SOLO> (g, Y, Y, X);            /* H = B + A */
      if (!neg)
        {
          gm_sub<L, SOLO> (g, X, v, u, N2);    /* F = D - C */
          gm_add<L, SOLO> (g, v, v, u);        /* G = D + C */
        }
      else
        {
          gm_add<L, SOLO> (g, X, v, u);
          gm_sub<L, SOLO> (g, v, v, u, N2);
        }
      /* Z = E, X = F, v = G, Y = H */
      if (WANTT3)
        gm_mul<L, SOLO> (g, T, Z, Y, N, np0);  /* T3 = E H */
      gm_mul<L, SOLO> (g, u, Z, X, N, np0);    /* X3 = E F */
      gm_mul<L, SOLO> (g, Z, X, v, N, np0);    /* Z3 = F G */
      gm_mul<L, SOLO> (g, Y, v, Y, N, np0);    /* Y3 = G H */
#pragma unroll
      for (int k = 0; k < L; k++)
        X[k] = u[k];
    }
  else
    {
      edw_ld<L, SH> (t, e, stride);
      gm_mul<L, SOLO> (g, u, X, t, N, np0);    /* A = X1 X2 */
      gm_add<L, SOLO> (g, X, X, Y);            /* X1 + Y1 */
      edw_ld<L, SH> (t, e + cs, stride);
      gm_mul<L, SOLO> (g, Y, Y, t, N, np0);    /* B = Y1 Y2 */
      edw_ld<L, SH> (v, e, stride);
      if (!neg)
        gm_add<L, SOLO> (g, t, t, v);          /* X2 + Y2 */
      else
        gm_sub<L, SOLO> (g, t, t, v, N2);      /* Y2 - X2 */
      gm_mul<L, SOLO> (g, X, X, t, N, np0);    /* P = (X1+Y1)(X2+Y2) */
      edw_ld<L, SH> (t, e + 2 * cs, stride);
      gm_mul<L, SOLO> (g, v, T, t, N, np0);    /* C = T1 dT2 */
      if constexpr (!AFF)
        {
          edw_ld<L, SH> (t, e + 3 * cs, stride);
          gm_mul<L, SOLO> (g, Z, Z, t, N, np0);  /* D = Z1 Z2 */
        }
      gm_sub<L, SOLO> (g, X, X, Y, N2);        /* P - B */
      if (!neg)
        {
          gm_sub<L, SOLO> (g, X, X, u, N2);    /* E = P - A - B */
          gm_sub<L, SOLO> (g, Y, Y, u, N2);    /* H = B - A */
          gm_sub<L, SOLO> (g, t, Z, v, N2);    /* F = D - C */
          gm_add<L, SOLO> (g, Z, Z, v);        /* G = D + C */
        }
      else
        {
          gm_add<L, SOLO> (g, X, X, u);
          gm_add<L, SOLO> (g, Y, Y, u);
          gm_add<L, SOLO> (g, t, Z, v);
          gm_sub<L, SOLO> (g, Z, Z, v, N2);
        }
      /* X = E, Y = H, t = F, Z = G */
      if (WANTT3)
        gm_mul<L, SOLO> (g, T, X, Y, N, np0);
      gm_mul<L, SOLO> (g, X, X, t, N, np0);    /* X3 = E F */
      gm_mul<L, SOLO> (g, Y, Z, Y, N, np0);    /* Y3 = G H */
      gm_mul<L, SOLO> (g, Z, t, Z, N, np0);    /* Z3 = F G */
    }
}

/* the precomputed (extended) form of a point: a = -1 (Y-X, Y+X, k T, 2Z),
   a = 1 (X, Y, k T, Z), k = 2d / d */
template<int L, bool SOLO, int A, class G>
GM_DEV void edw_put_entry (const G &g, uint32_t *e, uint32_t stride,
                           const uint32_t (&X)[L], const uint32_t (&Y)[L],
                           const uint32_t (&Z)[L], const uint32_t (&T)[L],
                           const uint32_t (&kd)[L], const uint32_t (&N)[L],
                           const uint32_t (&N2)[L], uint32_t np0)
{
  const size_t cs = (size_t) L * stride;
  uint32_t t[L];
  if constexpr (A == -1)
    {
      gm_sub<L, SOLO> (g, t, Y, X, N2);
      edw_st<L> (e, stride, t);
      gm_add<L, SOLO> (g, t, Y, X);
      edw_st<L> (e + cs, stride, t);
      gm_mul<L, SOLO> (g, t, T, kd, N, np0);
      edw_st<L> (e + 2 * cs, stride, t);
      gm_dbl<L, SOLO> (g, t, Z);
      edw_st<L> (e + 3 * cs, stride, t);
    }
  else
    {
      edw_st<L> (e, stride, X);
      edw_st<L> (e + cs, stride, Y);
      gm_mul<L, SOLO> (g, t, T, kd, N, np0);
      edw_st<L> (e + 2 * cs, stride, t);
      edw_st<L> (e + 3 * cs, stride, Z);
    }
}

/* r = a mod N for a < 2N (canonical residue) */
template<int L, bool SOLO, class G>
GM_DEV void edw_canon (const G &g, uint32_t (&r)[L], const uint32_t (&a)[L],
                       const uint32_t (&N)[L])
{
  gm_sub<L, SOLO> (g, r, a, N, N);
}

/* Table build, per thread.  pts: x, y, k (3 numbers, Montgomery form,
   < N; k = 2d for a = -1, d for a = 1).  P_j = (2j+1) P for j < nent, by
   P_(j+1) = P_j + 2P (2P in scr, 4 numbers, precomputed form).
   EXT: tab gets the precomputed extended entries (4 numbers each).
   RAW: tab gets X, Y, Z of every P_j (3 numbers), for a host normalisation.
   Otherwise (production): tab gets (X_j Q_(j-1), Y_j Q_(j-1), Z_j) with
   Q_j = Z_0 ... Z_j (Q_(-1) = 1), and prod gets Q_(nent-1), so that one
   inverse 1/Q_(nent-1) gives every x_j, y_j in edw_norm_kernel.  state
   gets X, Y, Z of P_top.  one = R mod N (n limbs, global). */
template<int L, bool SOLO, int A, bool EXT, bool RAW>
__global__ void __launch_bounds__ (GPU_TPB)
edw_build_kernel (const uint32_t * __restrict__ pts, uint32_t *tab,
                  uint32_t *scr, uint32_t *state, uint32_t *prod,
                  uint32_t nent, uint32_t top, uint32_t nthr,
                  const uint32_t * __restrict__ Ng,
                  const uint32_t * __restrict__ one, uint32_t np0,
                  uint32_t tpi, const gpu_edw_const kc)
{
  gm_group g;
  g.init (SOLO ? 1 : tpi);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t cs = (size_t) L * nthr;
  uint32_t N[L], N2[L], N4[L], X[L], Y[L], Z[L], T[L], kd[L], Q[L];
  edw_consts<L, SOLO> (g, N, N2, N4, kc, Ng);
  edw_ld<L> (X, pts + i, nthr);
  edw_ld<L> (Y, pts + cs + i, nthr);
  edw_ld<L> (kd, pts + 2 * cs + i, nthr);
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      Z[k] = one[g.lane * L + k];
      Q[k] = Z[k];
    }
  gm_mul<L, SOLO> (g, T, X, Y, N, np0);
  {
    uint32_t X2[L], Y2[L], Z2[L], T2[L];
#pragma unroll
    for (int k = 0; k < L; k++)
      {
        X2[k] = X[k]; Y2[k] = Y[k]; Z2[k] = Z[k];
      }
    edw_dbl<L, SOLO, A> (g, X2, Y2, Z2, T2, true, N, N2, N4, np0);
    edw_put_entry<L, SOLO, A> (g, scr + i, nthr, X2, Y2, Z2, T2, kd, N, N2,
                               np0);
  }
  const uint32_t ne = EXT ? 4 : 3;
#pragma unroll 1
  for (uint32_t j = 0; j < nent; j++)
    {
      uint32_t *e = tab + (size_t) j * ne * cs + i;
      if (EXT)
        edw_put_entry<L, SOLO, A> (g, e, nthr, X, Y, Z, T, kd, N, N2, np0);
      else if (RAW)
        {
          edw_st<L> (e, nthr, X);
          edw_st<L> (e + cs, nthr, Y);
          edw_st<L> (e + 2 * cs, nthr, Z);
        }
      else
        {
          uint32_t t[L];
          gm_mul<L, SOLO> (g, t, X, Q, N, np0);
          edw_st<L> (e, nthr, t);
          gm_mul<L, SOLO> (g, t, Y, Q, N, np0);
          edw_st<L> (e + cs, nthr, t);
          edw_st<L> (e + 2 * cs, nthr, Z);
          gm_mul<L, SOLO> (g, Q, Q, Z, N, np0);
        }
      if (j == top)
        {
          edw_st<L> (state + i, nthr, X);
          edw_st<L> (state + cs + i, nthr, Y);
          edw_st<L> (state + 2 * cs + i, nthr, Z);
        }
      if (j + 1 < nent)
        edw_add<L, SOLO, A, false, true> (g, X, Y, Z, T, scr + i, nthr, false,
                                          N, N2, np0);
    }
  if (!EXT && !RAW)
    edw_st<L> (prod + i, nthr, Q);
}

/* Product tree over instances (one number per instance, TPI threads each,
   thread-interleaved with nthr = cnt * TPI threads).  UP: out[e] =
   in[2e] in[2e+1] (in[2e] alone if 2e+1 = cnt_in).  DOWN: given out[e] =
   1 / (in[2e] in[2e+1]), in[2e] <- out[e] in[2e+1], in[2e+1] <- out[e]
   in[2e] (in place).  Threads past cnt_out * TPI repeat the last instance
   and store nothing. */
template<int L, bool SOLO>
__global__ void __launch_bounds__ (GPU_TPB)
edw_tree_kernel (int down, uint32_t *in, uint32_t cnt_in, uint32_t *out,
                 uint32_t cnt_out, const uint32_t * __restrict__ Ng,
                 uint32_t np0, uint32_t tpi, const gpu_edw_const kc)
{
  gm_group g;
  g.init (SOLO ? 1 : tpi);
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t T = SOLO ? 1 : tpi;
  uint32_t e = t / T;
  const bool live = e < cnt_out;
  if (!live)
    e = cnt_out - 1;
  const uint32_t lane = t % T;
  const uint32_t si = cnt_in * T, so = cnt_out * T;
  const uint32_t ia = 2 * e * T + lane, ib = (2 * e + 1) * T + lane;
  const bool hasb = 2 * e + 1 < cnt_in;
  const uint32_t io = e * T + lane;
  uint32_t N[L], N2[L], N4[L], a[L], b[L], r[L];
  edw_consts<L, SOLO> (g, N, N2, N4, kc, Ng);
  edw_ld<L, true> (a, in + ia, si);
  if (!down)
    {
      if (hasb)
        {
          edw_ld<L, true> (b, in + ib, si);
          gm_mul<L, SOLO> (g, r, a, b, N, np0);
        }
      else
#pragma unroll
        for (int k = 0; k < L; k++)
          r[k] = a[k];
      if (live)
        edw_st<L> (out + io, so, r);
    }
  else
    {
      uint32_t v[L];
      edw_ld<L, true> (v, out + io, so);
      if (hasb)
        {
          edw_ld<L, true> (b, in + ib, si);
          gm_mul<L, SOLO> (g, r, v, b, N, np0);
          gm_mul<L, SOLO> (g, b, v, a, N, np0);
          if (live)
            {
              edw_st<L> (in + ia, si, r);
              edw_st<L> (in + ib, si, b);
            }
        }
      else if (live)
        edw_st<L> (in + ia, si, v);
    }
}

/* Normalisation of a table made by edw_build_kernel (production form):
   inv = 1 / Q_(nent-1) per thread (from the tree).  Entry j becomes, for
   a = -1, (y - x, y + x, k x y) with x = X_j / Z_j, y = Y_j / Z_j, every
   number reduced below N; a = 1: (x, y, k x y). */
template<int L, bool SOLO, int A>
__global__ void __launch_bounds__ (GPU_TPB)
edw_norm_kernel (uint32_t *tab, const uint32_t * __restrict__ inv,
                 const uint32_t * __restrict__ pts, uint32_t nent,
                 uint32_t nthr, const uint32_t * __restrict__ Ng,
                 uint32_t np0, uint32_t tpi, const gpu_edw_const kc)
{
  gm_group g;
  g.init (SOLO ? 1 : tpi);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t cs = (size_t) L * nthr;
  uint32_t N[L], N2[L], N4[L], iv[L], kd[L];
  edw_consts<L, SOLO> (g, N, N2, N4, kc, Ng);
  edw_ld<L> (iv, inv + i, nthr);
  edw_ld<L> (kd, pts + 2 * cs + i, nthr);
#pragma unroll 1
  for (uint32_t j = nent; j-- > 0;)
    {
      uint32_t *e = tab + (size_t) j * 3 * cs + i;
      uint32_t x[L], y[L], t[L];
      edw_ld<L, true> (t, e, nthr);
      gm_mul<L, SOLO> (g, x, t, iv, N, np0);       /* x = X_j / Z_j */
      edw_ld<L, true> (t, e + cs, nthr);
      gm_mul<L, SOLO> (g, y, t, iv, N, np0);       /* y */
      edw_ld<L, true> (t, e + 2 * cs, nthr);
      gm_mul<L, SOLO> (g, iv, iv, t, N, np0);      /* 1 / Q_(j-1) */
      edw_canon<L, SOLO> (g, x, x, N);
      edw_canon<L, SOLO> (g, y, y, N);
      gm_mul<L, SOLO> (g, t, x, y, N, np0);
      gm_mul<L, SOLO> (g, t, t, kd, N, np0);       /* k x y */
      edw_canon<L, SOLO> (g, t, t, N);
      edw_st<L> (e + 2 * cs, nthr, t);
      if (A == -1)
        {
          gm_sub<L, SOLO> (g, t, y, x, N);         /* y - x */
          edw_st<L> (e, nthr, t);
          gm_add<L, SOLO> (g, t, y, x);
          edw_canon<L, SOLO> (g, t, t, N);         /* y + x */
          edw_st<L> (e + cs, nthr, t);
        }
      else
        {
          edw_st<L> (e, nthr, x);
          edw_st<L> (e + cs, nthr, y);
        }
    }
}

/* Register cap (min blocks per SM) of the stage-1 kernel; -DGPU_EDW_MINB=k
   sets it for every L (benchmarks). */
template<int L, bool SOLO>
struct gpu_edw_minb {
#ifdef GPU_EDW_MINB
  static constexpr int value = GPU_EDW_MINB;
#else
  static constexpr int value = (SOLO && L == 11) ? 4 : 1;
#endif
};

/* Stage 1: ops [0, nops) of the shared op stream (gpu_edw.h); state X, Y,
   Z per thread, tab as made by edw_build_kernel + edw_norm_kernel (AFF,
   3 numbers per entry) or the extended entries (4 numbers). */
template<int L, bool SOLO, int A = -1, bool AFF = true>
__global__ void __launch_bounds__ (GPU_TPB, (gpu_edw_minb<L, SOLO>::value))
edw_stage1_kernel (const uint32_t * __restrict__ ops, uint32_t nops,
                   uint32_t * __restrict__ state,
                   const uint32_t * __restrict__ tab, uint32_t nthr,
                   const uint32_t * __restrict__ Ng, uint32_t np0,
                   uint32_t tpi, const gpu_edw_const kc)
{
  gm_group g;
  g.init (SOLO ? 1 : tpi);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t cs = (size_t) L * nthr;
  const uint32_t ne = AFF ? 3 : 4;
  uint32_t N[L], N2[L], N4[L], X[L], Y[L], Z[L], T[L];
  edw_consts<L, SOLO> (g, N, N2, N4, kc, Ng);
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      X[k] = state[k * nthr + i];
      Y[k] = state[cs + k * nthr + i];
      Z[k] = state[2 * cs + k * nthr + i];
      T[k] = 0;
    }
#pragma unroll 1
  for (uint32_t o = 0; o < nops; o++)
    {
      const uint32_t c = ops[o];
      const uint32_t nd = c >> 16;
      const bool add = !(c & GPU_EDW_OP_NOADD);
      const uint32_t *e = tab + (size_t) (c & GPU_EDW_OP_IDX) * ne * cs + i;
#pragma unroll 1
      for (uint32_t j = 0; j < nd; j++)
        edw_dbl<L, SOLO, A> (g, X, Y, Z, T, add && j + 1 == nd, N, N2, N4,
                             np0);
      if (add)
        edw_add<L, SOLO, A, AFF, false> (g, X, Y, Z, T, e, nthr,
                                         (c & GPU_EDW_OP_NEG) != 0, N, N2,
                                         np0);
    }
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      state[k * nthr + i] = X[k];
      state[cs + k * nthr + i] = Y[k];
      state[2 * cs + k * nthr + i] = Z[k];
    }
}

/* the production kernels of one shape, for the registry (gpu_kernels.h) */
template<int L, bool SOLO>
inline void
gpu_edw_fill (gpu_edw_fns *f)
{
  f->s1 = edw_stage1_kernel<L, SOLO, -1, true>;
  f->build = edw_build_kernel<L, SOLO, -1, false, false>;
  f->tree = edw_tree_kernel<L, SOLO>;
  f->norm = edw_norm_kernel<L, SOLO, -1>;
}

#endif /* _GPU_EDW_KERNEL_CUH */
