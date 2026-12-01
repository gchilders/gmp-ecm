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
#ifndef GPU_NO_EDW_SP
#include "gpu_sp.cuh"
#endif

/* Arithmetic policy of the stage-1 loop: the generic Montgomery product of
   gpu_mont.cuh (modulus N, every kernel) or, for the special-form kernels
   of inputs dividing 2^nb -/+ 1, gpu_sp_ar (gpu_sp.cuh: modulus F, solo
   only).  The table build, tree and normalisation always run modulo N. */
struct gpu_edw_ar_mont {
  static constexpr bool special = false;
  template<int L, bool SOLO, class G>
  GM_DEV static void mul (const G &g, uint32_t (&r)[L], const uint32_t (&a)[L],
                          const uint32_t (&b)[L], const uint32_t (&m)[L],
                          uint32_t mp0)
  {
    gm_mul<L, SOLO> (g, r, a, b, m, mp0);
  }
  template<int L, bool SOLO, class G>
  GM_DEV static void sqr (const G &g, uint32_t (&r)[L], const uint32_t (&a)[L],
                          const uint32_t (&m)[L], uint32_t mp0)
  {
    gm_sqr<L, SOLO> (g, r, a, m, mp0);
  }
};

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
template<int L, bool SOLO, int A, class AR = gpu_edw_ar_mont, class G>
GM_DEV void edw_dbl (const G &g, uint32_t (&X)[L], uint32_t (&Y)[L],
                     uint32_t (&Z)[L], uint32_t (&T)[L], bool wantT,
                     const uint32_t (&N)[L], const uint32_t (&N2)[L],
                     const uint32_t (&N4)[L], uint32_t np0)
{
  uint32_t a[L], b[L], s[L], z[L];
  AR::template sqr<L, SOLO> (g, a, X, N, np0); /* A = X^2 */
  AR::template sqr<L, SOLO> (g, b, Y, N, np0); /* B = Y^2 */
  gm_add<L, SOLO> (g, s, X, Y);
  AR::template sqr<L, SOLO> (g, s, s, N, np0); /* (X+Y)^2 */
  AR::template sqr<L, SOLO> (g, z, Z, N, np0); /* Z^2 */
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
    AR::template mul<L, SOLO> (g, T, s, X, N, np0); /* T3 = E H */
  AR::template mul<L, SOLO> (g, Y, b, X, N, np0); /* Y3 = G H */
  AR::template mul<L, SOLO> (g, X, s, z, N, np0); /* X3 = E F */
  AR::template mul<L, SOLO> (g, Z, z, b, N, np0); /* Z3 = F G */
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
         class AR = gpu_edw_ar_mont, class G>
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
      AR::template mul<L, SOLO> (g, X, u, t, N, np0); /* A */
      edw_ld<L, SH> (t, e + (neg ? 0 : cs), stride);
      AR::template mul<L, SOLO> (g, Y, v, t, N, np0); /* B */
      edw_ld<L, SH> (t, e + 2 * cs, stride);
      AR::template mul<L, SOLO> (g, u, T, t, N, np0); /* C */
      if constexpr (AFF)
        gm_dbl<L, SOLO> (g, v, Z);             /* D = 2 Z1 */
      else
        {
          edw_ld<L, SH> (t, e + 3 * cs, stride);
          AR::template mul<L, SOLO> (g, v, Z, t, N, np0); /* D */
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
        AR::template mul<L, SOLO> (g, T, Z, Y, N, np0); /* T3 = E H */
      AR::template mul<L, SOLO> (g, u, Z, X, N, np0); /* X3 = E F */
      AR::template mul<L, SOLO> (g, Z, X, v, N, np0); /* Z3 = F G */
      AR::template mul<L, SOLO> (g, Y, v, Y, N, np0); /* Y3 = G H */
#pragma unroll
      for (int k = 0; k < L; k++)
        X[k] = u[k];
    }
  else
    {
      edw_ld<L, SH> (t, e, stride);
      AR::template mul<L, SOLO> (g, u, X, t, N, np0); /* A = X1 X2 */
      gm_add<L, SOLO> (g, X, X, Y);            /* X1 + Y1 */
      edw_ld<L, SH> (t, e + cs, stride);
      AR::template mul<L, SOLO> (g, Y, Y, t, N, np0); /* B = Y1 Y2 */
      edw_ld<L, SH> (v, e, stride);
      if (!neg)
        gm_add<L, SOLO> (g, t, t, v);          /* X2 + Y2 */
      else
        gm_sub<L, SOLO> (g, t, t, v, N2);      /* Y2 - X2 */
      AR::template mul<L, SOLO> (g, X, X, t, N, np0); /* P = (X1+Y1)(X2+Y2) */
      edw_ld<L, SH> (t, e + 2 * cs, stride);
      AR::template mul<L, SOLO> (g, v, T, t, N, np0); /* C = T1 dT2 */
      if constexpr (!AFF)
        {
          edw_ld<L, SH> (t, e + 3 * cs, stride);
          AR::template mul<L, SOLO> (g, Z, Z, t, N, np0); /* D = Z1 Z2 */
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
        AR::template mul<L, SOLO> (g, T, X, Y, N, np0);
      AR::template mul<L, SOLO> (g, X, X, t, N, np0); /* X3 = E F */
      AR::template mul<L, SOLO> (g, Y, Z, Y, N, np0); /* Y3 = G H */
      AR::template mul<L, SOLO> (g, Z, t, Z, N, np0); /* Z3 = F G */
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

/* Rolled pieces of the production table build (compile time: the build
   runs once per curve, so its code size matters more than its speed). */

/* X, Y, Z, T = E F, G H, F G, E H as one product in a 4-pass loop over
   five rotating slots (E, H, G, F, E): S0 <- S0 S1, then rotate. */
template<int L, bool SOLO, class G>
GM_DEV void edw_out4_rolled (const G &g, uint32_t (&E)[L], uint32_t (&F)[L],
                             uint32_t (&Gg)[L], uint32_t (&H)[L],
                             uint32_t (&X)[L], uint32_t (&Y)[L],
                             uint32_t (&Z)[L], uint32_t (&T)[L],
                             const uint32_t (&N)[L], uint32_t np0)
{
  uint32_t S0[L], S1[L], S2[L], S3[L], S4[L];
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      S0[k] = E[k]; S1[k] = H[k]; S2[k] = Gg[k]; S3[k] = F[k]; S4[k] = E[k];
    }
#pragma unroll 1
  for (int q = 0; q < 4; q++)
    {
      gm_mul<L, SOLO> (g, S0, S0, S1, N, np0);
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          uint32_t t = S0[k];
          S0[k] = S1[k]; S1[k] = S2[k]; S2[k] = S3[k]; S3[k] = S4[k];
          S4[k] = t;
        }
    }
  /* (S0 .. S4) = (E, T, Y, Z, X) */
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      T[k] = S1[k]; Y[k] = S2[k]; Z[k] = S3[k]; X[k] = S4[k];
    }
}

/* the doubling of the build, with T: dbl-2008-hwcd as edw_dbl (a = -1) */
template<int L, bool SOLO, class G>
GM_DEV void edw_dbl_front_b (const G &g, const uint32_t (&X)[L],
                             const uint32_t (&Y)[L], const uint32_t (&Z)[L],
                             uint32_t (&E)[L], uint32_t (&F)[L],
                             uint32_t (&Gg)[L], uint32_t (&H)[L],
                             const uint32_t (&N)[L], const uint32_t (&N2)[L],
                             uint32_t np0)
{
  uint32_t a[L];
  gm_add<L, SOLO> (g, E, X, Y);
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      H[k] = X[k]; Gg[k] = Y[k]; F[k] = Z[k];
    }
#pragma unroll 1
  for (int q = 0; q < 4; q++)
    {
      gm_sqr<L, SOLO> (g, a, H, N, np0);
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          H[k] = Gg[k]; Gg[k] = E[k]; E[k] = F[k]; F[k] = a[k];
        }
    }
#pragma unroll
  for (int k = 0; k < L; k++)
    a[k] = H[k];
  gm_sub<L, SOLO> (g, E, E, a, N2);
  gm_sub<L, SOLO> (g, E, E, Gg, N2);           /* E = 2XY */
  gm_dbl<L, SOLO> (g, F, F);                   /* C = 2Z^2 */
  gm_add<L, SOLO> (g, H, a, Gg);               /* H' = A + B */
  gm_sub<L, SOLO> (g, Gg, Gg, a, N2);          /* G = B - A */
  gm_sub<L, SOLO> (g, F, F, Gg, N2);           /* F' = C - G */
}

/* Q + P2 with P2 = e extended (Y-X, Y+X, 2dT, 2Z), as edw_add<A = -1,
   extended, T3>: A, B, C, D as one product in a 4-pass loop (slots
   Y-X, Y+X, T, Z), then E, F, G, H and edw_out4_rolled. */
template<int L, bool SOLO, class G>
GM_DEV void edw_add_ext_rolled (const G &g, uint32_t (&X)[L], uint32_t (&Y)[L],
                                uint32_t (&Z)[L], uint32_t (&T)[L],
                                const uint32_t *e, uint32_t stride,
                                const uint32_t (&N)[L], const uint32_t (&N2)[L],
                                uint32_t np0)
{
  const size_t cs = (size_t) L * stride;
  uint32_t E[L], F[L], Gg[L], H[L];
  gm_sub<L, SOLO> (g, E, Y, X, N2);
  gm_add<L, SOLO> (g, H, Y, X);
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      F[k] = T[k]; Gg[k] = Z[k];
    }
#pragma unroll 1
  for (uint32_t q = 0; q < 4; q++)
    {
      uint32_t t[L];
      edw_ld<L, true> (t, e + q * cs, stride);
      gm_mul<L, SOLO> (g, t, E, t, N, np0);
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          E[k] = H[k]; H[k] = F[k]; F[k] = Gg[k]; Gg[k] = t[k];
        }
    }
  /* E = A, H = B, F = C, Gg = D */
  uint32_t t[L];
  gm_sub<L, SOLO> (g, t, H, E, N2);            /* E = B - A */
  gm_add<L, SOLO> (g, H, H, E);                /* H = B + A */
#pragma unroll
  for (int k = 0; k < L; k++)
    E[k] = t[k];
  gm_sub<L, SOLO> (g, t, Gg, F, N2);           /* F = D - C */
  gm_add<L, SOLO> (g, Gg, Gg, F);              /* G = D + C */
#pragma unroll
  for (int k = 0; k < L; k++)
    F[k] = t[k];
  edw_out4_rolled<L, SOLO> (g, E, F, Gg, H, X, Y, Z, T, N, np0);
}

/* Table build, per thread.  pts: x, y, k (3 numbers, Montgomery form,
   < N; k = 2d for a = -1, d for a = 1).  P_j = (2j+1) P for j < nent, by
   P_(j+1) = P_j + 2P (2P in scr numbers 0..3, precomputed form).
   EXT: tab gets the precomputed extended entries (4 numbers each).
   RAW: tab gets X, Y, Z of every P_j (3 numbers), for a host normalisation.
   Otherwise (production): tab gets (X_j Q_(j-1), Y_j Q_(j-1), Z_j) with
   Q_j = Z_0 ... Z_j (Q_(-1) = 1), and prod gets Q_(nent-1), so that one
   inverse 1/Q_(nent-1) gives every x_j, y_j in edw_norm_kernel.  state
   gets X, Y, Z of P_top.  one = R mod N (n limbs, global).  A launch does
   the entries [j0, j1) (paced launches); between launches X, Y, Z, T, Q
   wait in scr numbers 4..8. */
template<int L, bool SOLO, int A, bool EXT, bool RAW>
__global__ void __launch_bounds__ (GPU_TPB)
edw_build_kernel (const uint32_t * __restrict__ pts, uint32_t *tab,
                  uint32_t *scr, uint32_t *state, uint32_t *prod,
                  uint32_t j0, uint32_t j1, uint32_t nent, uint32_t top,
                  uint32_t nthr, const uint32_t * __restrict__ Ng,
                  const uint32_t * __restrict__ one, uint32_t np0,
                  uint32_t tpi, const gpu_edw_const kc)
{
  gm_group g;
  g.init (SOLO ? 1 : tpi);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t cs = (size_t) L * nthr;
  uint32_t N[L], N2[L], N4[L], X[L], Y[L], Z[L], T[L], kd[L], Q[L];
  edw_consts<L, SOLO> (g, N, N2, N4, kc, Ng);
  edw_ld<L> (kd, pts + 2 * cs + i, nthr);
  uint32_t *sv = scr + 4 * cs + i;
  /* production (a = -1, normalised table): the rolled pieces above */
  constexpr bool PROD = A == -1 && !EXT && !RAW;
  if (PROD && j0 == 0)
    {
      edw_ld<L> (X, pts + i, nthr);
      edw_ld<L> (Y, pts + cs + i, nthr);
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          Z[k] = one[g.lane * L + k];
          Q[k] = Z[k];
        }
      gm_mul<L, SOLO> (g, T, X, Y, N, np0);
      uint32_t E[L], F[L], Gg[L], H[L], X2[L], Y2[L], Z2[L], T2[L];
      edw_dbl_front_b<L, SOLO> (g, X, Y, Z, E, F, Gg, H, N, N2, np0);
      edw_out4_rolled<L, SOLO> (g, E, F, Gg, H, X2, Y2, Z2, T2, N, np0);
      edw_put_entry<L, SOLO, A> (g, scr + i, nthr, X2, Y2, Z2, T2, kd, N, N2,
                                 np0);
    }
  else if (j0 == 0)
    {
      edw_ld<L> (X, pts + i, nthr);
      edw_ld<L> (Y, pts + cs + i, nthr);
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          Z[k] = one[g.lane * L + k];
          Q[k] = Z[k];
        }
      gm_mul<L, SOLO> (g, T, X, Y, N, np0);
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
  else
    {
      edw_ld<L, true> (X, sv, nthr);
      edw_ld<L, true> (Y, sv + cs, nthr);
      edw_ld<L, true> (Z, sv + 2 * cs, nthr);
      edw_ld<L, true> (T, sv + 3 * cs, nthr);
      edw_ld<L, true> (Q, sv + 4 * cs, nthr);
    }
  const uint32_t ne = EXT ? 4 : 3;
#pragma unroll 1
  for (uint32_t j = j0; j < j1; j++)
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
          /* X Q, Y Q stored, Q <- Z Q: one product in a 3-pass loop */
          edw_st<L> (e + 2 * cs, nthr, Z);
#pragma unroll 1
          for (uint32_t q = 0; q < 3; q++)
            {
              uint32_t t[L];
#pragma unroll
              for (int k = 0; k < L; k++)
                t[k] = q == 0 ? X[k] : q == 1 ? Y[k] : Z[k];
              gm_mul<L, SOLO> (g, t, t, Q, N, np0);
              if (q < 2)
                edw_st<L> (e + q * cs, nthr, t);
              else
#pragma unroll
                for (int k = 0; k < L; k++)
                  Q[k] = t[k];
            }
        }
      if (j == top)
        {
          edw_st<L> (state + i, nthr, X);
          edw_st<L> (state + cs + i, nthr, Y);
          edw_st<L> (state + 2 * cs + i, nthr, Z);
        }
      if (j + 1 < nent)
        {
          if (PROD)
            edw_add_ext_rolled<L, SOLO> (g, X, Y, Z, T, scr + i, nthr, N, N2,
                                         np0);
          else
            edw_add<L, SOLO, A, false, true, true> (g, X, Y, Z, T, scr + i,
                                                    nthr, false, N, N2, np0);
        }
    }
  if (j1 < nent)
    {
      edw_st<L> (sv, nthr, X);
      edw_st<L> (sv + cs, nthr, Y);
      edw_st<L> (sv + 2 * cs, nthr, Z);
      edw_st<L> (sv + 3 * cs, nthr, T);
      edw_st<L> (sv + 4 * cs, nthr, Q);
    }
  else if (!EXT && !RAW)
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
          /* v b, v a: one product in a 2-pass loop (compile time) */
          edw_ld<L, true> (b, in + ib, si);
#pragma unroll 1
          for (int q = 0; q < 2; q++)
            {
              gm_mul<L, SOLO> (g, r, v, b, N, np0);
              if (live)
                edw_st<L> (in + (q == 0 ? ia : ib), si, r);
#pragma unroll
              for (int k = 0; k < L; k++)
                b[k] = a[k];
            }
        }
      else if (live)
        edw_st<L> (in + ia, si, v);
    }
}

/* Normalisation of a table made by edw_build_kernel (production form):
   inv = 1 / Q_(nent-1) per thread (from the tree).  Entry j becomes, for
   a = -1, (y - x, y + x, k x y) with x = X_j / Z_j, y = Y_j / Z_j, every
   number reduced below N; a = 1: (x, y, k x y).  A launch does the
   entries j1 - 1 down to j0 and leaves 1 / Q_(j0-1) in inv. */
template<int L, bool SOLO, int A>
__global__ void __launch_bounds__ (GPU_TPB)
edw_norm_kernel (uint32_t *tab, uint32_t *inv,
                 const uint32_t * __restrict__ pts, uint32_t j0, uint32_t j1,
                 uint32_t nthr, const uint32_t * __restrict__ Ng,
                 uint32_t np0, uint32_t tpi, const gpu_edw_const kc)
{
  gm_group g;
  g.init (SOLO ? 1 : tpi);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t cs = (size_t) L * nthr;
  uint32_t N[L], N2[L], N4[L], iv[L], kd[L];
  edw_consts<L, SOLO> (g, N, N2, N4, kc, Ng);
  edw_ld<L, true> (iv, inv + i, nthr);
  edw_ld<L> (kd, pts + 2 * cs + i, nthr);
#pragma unroll 1
  for (uint32_t j = j1; j-- > j0;)
    {
      uint32_t *e = tab + (size_t) j * 3 * cs + i;
      uint32_t x[L], y[L], t[L];
      /* x = X_j / Z_j, y = Y_j / Z_j, 1 / Q_(j-1) = Z_j / Q_j: one
         product in a 3-pass loop, the results rotating through x, y, t */
#pragma unroll 1
      for (uint32_t q = 0; q < 3; q++)
        {
          uint32_t r[L];
          edw_ld<L, true> (r, e + q * cs, nthr);
          gm_mul<L, SOLO> (g, r, r, iv, N, np0);
#pragma unroll
          for (int k = 0; k < L; k++)
            {
              x[k] = y[k];
              y[k] = t[k];
              t[k] = r[k];
            }
        }
#pragma unroll
      for (int k = 0; k < L; k++)
        iv[k] = t[k];
      edw_canon<L, SOLO> (g, x, x, N);
      edw_canon<L, SOLO> (g, y, y, N);
      /* k x y: one product in a 2-pass loop (x y, then k) */
#pragma unroll
      for (int k = 0; k < L; k++)
        t[k] = x[k];
#pragma unroll 1
      for (int q = 0; q < 2; q++)
        {
          uint32_t b[L];
#pragma unroll
          for (int k = 0; k < L; k++)
            b[k] = q == 0 ? y[k] : kd[k];
          gm_mul<L, SOLO> (g, t, t, b, N, np0);
        }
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
  edw_st<L> (inv + i, nthr, iv);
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

/* The stage-1 loop of the production kernel (a = -1, affine table) is
   laid out to keep its code small.  At L >= 27 the straight-line doubling
   + addition of the prototype is ~380 KB of SASS: more than the SM keeps
   of a loop whose two paths alternate, and the warps stalled on
   instruction fetch (ncu "no instruction" stalls, PERF_LOG F-K).  Layout
   (layout 2, gpu_edw_layout below):
     doubling   front: 4S (gpu_edw_rollsqr: one squaring in a 4-pass loop,
                the operands rotating) -> E, F, G, H
     addition   front: T = E' H' of the doubling before it (E', H' saved in
                the state buffer, which is free while the kernel runs), A, B,
                C: one product in a 4-pass loop -> E, F, G, H
     both       the same 3M output stage X3 = E F, Y3 = G H, Z3 = F G
   so every product of the loop exists once or twice in the code, and no
   product runs only before an addition (the prototype's T3 = E H).
   Layout 1 (benchmarks only): the shared output stage computes T3 = E H
   too (unrolled, 4M) and the addition front has 3 passes; 0 (L <= 22):
   the prototype's straight-line loop (edw_dbl / edw_add). */
/* Layout per L (gpu_edw_stage1 against the -param 2 ladder per bit, or
   edw_bench with a libecm without Edwards kernels; see PERF_LOG F-K):
     L <= 22    layout 0, the prototype's straight-line loop: fastest there
                (layout 1, shared output stage + rolled squarings: L 11 /
                17 / 21 / 22 0.881 / 0.864 / 0.828 / 0.850 against 0.840 /
                0.833 / 0.811 / 0.823; layout 2: L 17 0.873, L 22 0.831;
                rolled squarings alone at L 7: 0.920 against 0.842);
     >= 23      layout 2, all rolled: the straight-line loop no longer fits
                the instruction cache (L 26 0.824 against 0.885, L 27 0.830
                against 0.925, L 32 0.839 against 0.913).
   -DGPU_EDW_SPLIT=k / -DGPU_EDW_ROLLSQR=0|1 force a layout / the rolled
   squarings for every L (benchmarks; a benchmark that instantiates the
   kernels itself must link a libecm built with the same settings, or the
   CUDA runtime may run either copy of a kernel). */
template<int L>
struct gpu_edw_layout {
#ifdef GPU_EDW_SPLIT
  static constexpr int value = GPU_EDW_SPLIT;
#else
  static constexpr int value = L >= 23 ? 2 : 0;
#endif
};
template<int L>
struct gpu_edw_rollsqr {
#ifdef GPU_EDW_ROLLSQR
  static constexpr bool value = GPU_EDW_ROLLSQR;
#else
  static constexpr bool value = true;
#endif
};

/* Layout and register cap of the special-form kernels (gpu_sp.cuh),
   measured with gpu_dev/sp_bench.cu (PERF_LOG H): layout 0 (straight
   line) up to L = 23, layout 2 (rolled) from 24, where the products also
   switch to Karatsuba (gpu_sp_kara); e.g. L 22 / 23: 1.07 / 1.16 ns per
   curve-bit straight-line against 1.10 / 1.21 rolled, L 24 / 25: 1.26 /
   1.38-1.41 rolled against 1.32 / 1.49.  -DGPU_EDW_SP_SPLIT=k /
   -DGPU_EDW_SP_MINB=k force them (benchmarks). */
template<int L>
struct gpu_edw_sp_layout {
#ifdef GPU_EDW_SP_SPLIT
  static constexpr int value = GPU_EDW_SP_SPLIT;
#else
  static constexpr int value = L >= 24 ? 2 : 0;
#endif
};
template<int L>
struct gpu_edw_sp_minb {
#ifdef GPU_EDW_SP_MINB
  static constexpr int value = GPU_EDW_SP_MINB;
#else
  static constexpr int value = 1;
#endif
};

/* stores / loads the compiler cannot forward to each other (a forwarded
   value would stay in registers, which is what the store is for) */
template<int L>
GM_DEV void edw_st_cg (uint32_t *p, uint32_t stride, const uint32_t (&r)[L])
{
#pragma unroll
  for (int k = 0; k < L; k++)
    asm volatile ("st.global.cg.u32 [%0], %1;" :: "l" (p + (size_t) k * stride),
                  "r" (r[k]));
}
template<int L>
GM_DEV void edw_ld_cg (uint32_t (&r)[L], const uint32_t *p, uint32_t stride)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    asm volatile ("ld.global.cg.u32 %0, [%1];" : "=r" (r[k])
                  : "l" (p + (size_t) k * stride));
}

/* doubling front: E, F' = -F, G, H' = -H of dbl-2008-hwcd (a = -1) */
template<int L, bool SOLO, class AR = gpu_edw_ar_mont, class G>
GM_DEV void edw_dbl_front (const G &g, const uint32_t (&X)[L],
                           const uint32_t (&Y)[L], const uint32_t (&Z)[L],
                           uint32_t (&E)[L], uint32_t (&F)[L],
                           uint32_t (&Gg)[L], uint32_t (&H)[L],
                           const uint32_t (&N)[L], const uint32_t (&N2)[L],
                           uint32_t np0)
{
  uint32_t a[L];
  if (gpu_edw_rollsqr<L>::value)
    {
      /* H, Gg, E, F = X, Y, X + Y, Z, squared in place by one squaring in a
         4-pass loop, the slots rotating: then A, B, (X+Y)^2, Z^2 */
      gm_add<L, SOLO> (g, E, X, Y);
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          H[k] = X[k];
          Gg[k] = Y[k];
          F[k] = Z[k];
        }
#pragma unroll 1
      for (int q = 0; q < 4; q++)
        {
          AR::template sqr<L, SOLO> (g, a, H, N, np0);
#pragma unroll
          for (int k = 0; k < L; k++)
            {
              H[k] = Gg[k];
              Gg[k] = E[k];
              E[k] = F[k];
              F[k] = a[k];
            }
        }
#pragma unroll
      for (int k = 0; k < L; k++)
        a[k] = H[k];                           /* A */
    }
  else
    {
      gm_add<L, SOLO> (g, E, X, Y);
      AR::template sqr<L, SOLO> (g, a, X, N, np0); /* A = X^2 */
      AR::template sqr<L, SOLO> (g, Gg, Y, N, np0); /* B = Y^2 */
      AR::template sqr<L, SOLO> (g, E, E, N, np0); /* (X+Y)^2 */
      AR::template sqr<L, SOLO> (g, F, Z, N, np0); /* Z^2 */
    }
  gm_sub<L, SOLO> (g, E, E, a, N2);
  gm_sub<L, SOLO> (g, E, E, Gg, N2);           /* E = 2XY */
  gm_dbl<L, SOLO> (g, F, F);                   /* C = 2Z^2 */
  gm_add<L, SOLO> (g, H, a, Gg);               /* H' = A + B */
  gm_sub<L, SOLO> (g, Gg, Gg, a, N2);          /* G = B - A */
  gm_sub<L, SOLO> (g, F, F, Gg, N2);           /* F' = C - G */
}

/* addition front, a = -1, affine entry e = (y-x, y+x, 2dxy) (sign: swap
   e0 / e1 and F / G).  SPLIT 2: T = E' H' (E', H' of the doubling before,
   at sv and sv + cs), A = (Y-X) e0, B = (Y+X) e1, C = T e2: one product
   in a 4-pass loop, the operands rotating through three slots; SPLIT 1:
   T given, 3 passes.  D = 2Z; then E = B - A, H = B + A, F = D - C,
   G = D + C. */
template<int L, bool SOLO, int S, class AR = gpu_edw_ar_mont, class G>
GM_DEV void edw_add_front (const G &g, const uint32_t (&X)[L],
                           const uint32_t (&Y)[L], const uint32_t (&Z)[L],
                           const uint32_t (&T)[L], const uint32_t *e,
                           const uint32_t *sv, uint32_t stride, bool neg,
                           uint32_t (&E)[L], uint32_t (&F)[L],
                           uint32_t (&Gg)[L], uint32_t (&H)[L],
                           const uint32_t (&N)[L], const uint32_t (&N2)[L],
                           uint32_t np0)
{
  const size_t cs = (size_t) L * stride;
  /* slots E, H, F */
  const uint32_t q0 = S >= 2 ? 0 : 1;
  if (S >= 2)
    {
      edw_ld_cg<L> (E, sv, stride);            /* E' */
      gm_sub<L, SOLO> (g, H, Y, X, N2);
      gm_add<L, SOLO> (g, F, Y, X);
    }
  else
    {
      gm_sub<L, SOLO> (g, E, Y, X, N2);
      gm_add<L, SOLO> (g, H, Y, X);
#pragma unroll
      for (int k = 0; k < L; k++)
        F[k] = T[k];
    }
#pragma unroll 1
  for (uint32_t q = q0; q < 4; q++)
    {
      uint32_t t[L];
      if (q == 0)
        edw_ld_cg<L> (t, sv + cs, stride);     /* H' */
      else
        {
          const uint32_t c = q == 3 ? 2 : ((q - 1) ^ (neg ? 1 : 0));
          edw_ld<L, true> (t, e + c * cs, stride);
        }
      AR::template mul<L, SOLO> (g, t, E, t, N, np0);
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          E[k] = H[k];
          H[k] = F[k];
          F[k] = t[k];
        }
    }
  /* E = A, H = B, F = C */
  uint32_t t[L];
  gm_dbl<L, SOLO> (g, Gg, Z);                  /* D = 2 Z1 */
  gm_sub<L, SOLO> (g, t, H, E, N2);            /* B - A */
  gm_add<L, SOLO> (g, H, H, E);                /* H = B + A */
#pragma unroll
  for (int k = 0; k < L; k++)
    E[k] = t[k];                               /* E = B - A */
  if (!neg)
    {
      gm_sub<L, SOLO> (g, t, Gg, F, N2);       /* F = D - C */
      gm_add<L, SOLO> (g, Gg, Gg, F);          /* G = D + C */
    }
  else
    {
      gm_add<L, SOLO> (g, t, Gg, F);
      gm_sub<L, SOLO> (g, Gg, Gg, F, N2);
    }
#pragma unroll
  for (int k = 0; k < L; k++)
    F[k] = t[k];
}

/* the shared output stage: X3 = E F, Y3 = G H, Z3 = F G (SPLIT 1: and
   T3 = E H if WANTT).  GPU_EDW_ROLLOUT (SPLIT 2): one product in a 3-pass
   loop, in place on four rotating slots (H, G, F, E): S0 <- S0 S1, then
   (S0, S1, S2, S3) <- (S1, S2, S3, S0), which gives Y = H G, Z = G F,
   X = F E.  E, F, G, H are destroyed. */
#ifndef GPU_EDW_ROLLOUT
#define GPU_EDW_ROLLOUT 1
#endif
template<int L, bool SOLO, int S, class AR = gpu_edw_ar_mont, class G>
GM_DEV void edw_out (const G &g, uint32_t (&E)[L], uint32_t (&F)[L],
                     uint32_t (&Gg)[L], uint32_t (&H)[L], uint32_t (&X)[L],
                     uint32_t (&Y)[L], uint32_t (&Z)[L], uint32_t (&T)[L],
                     bool wantT, const uint32_t (&N)[L], uint32_t np0)
{
  if (S >= 2 && GPU_EDW_ROLLOUT)
    {
#pragma unroll 1
      for (int q = 0; q < 3; q++)
        {
          AR::template mul<L, SOLO> (g, H, H, Gg, N, np0);
#pragma unroll
          for (int k = 0; k < L; k++)
            {
              uint32_t t = H[k];
              H[k] = Gg[k];
              Gg[k] = F[k];
              F[k] = E[k];
              E[k] = t;
            }
        }
      /* (H, G, F, E) = (E, Y, Z, X) */
#pragma unroll
      for (int k = 0; k < L; k++)
        {
          X[k] = E[k];
          Y[k] = Gg[k];
          Z[k] = F[k];
        }
      return;
    }
  if (S == 1 && wantT)
    AR::template mul<L, SOLO> (g, T, E, H, N, np0);
  AR::template mul<L, SOLO> (g, Y, Gg, H, N, np0);
  AR::template mul<L, SOLO> (g, X, E, F, N, np0);
  AR::template mul<L, SOLO> (g, Z, F, Gg, N, np0);
}

/* Stage 1: ops [0, nops) of the shared op stream (gpu_edw.h); state X, Y,
   Z per thread, tab as made by edw_build_kernel + edw_norm_kernel (AFF,
   3 numbers per entry) or the extended entries (4 numbers). */
template<int L, bool SOLO, int A = -1, bool AFF = true,
         class AR = gpu_edw_ar_mont>
__global__ void __launch_bounds__ (GPU_TPB,
                                   (AR::special ? gpu_edw_sp_minb<L>::value
                                    : gpu_edw_minb<L, SOLO>::value))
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
      const bool neg = (c & GPU_EDW_OP_NEG) != 0;
      const uint32_t *e = tab + (size_t) (c & GPU_EDW_OP_IDX) * ne * cs + i;
      constexpr int S = AR::special ? gpu_edw_sp_layout<L>::value
                                    : gpu_edw_layout<L>::value;
      if constexpr (S != 0 && A == -1 && AFF)
        {
          const uint32_t nst = nd + (add ? 1 : 0);
#pragma unroll 1
          for (uint32_t j = 0; j < nst; j++)
            {
              uint32_t E[L], F[L], Gg[L], H[L];
              if (j < nd)
                {
                  edw_dbl_front<L, SOLO, AR> (g, X, Y, Z, E, F, Gg, H, N,
                                              N2, np0);
                  /* the addition next takes T = E H from here */
                  if (S >= 2 && add && j + 1 == nd)
                    {
                      edw_st_cg<L> (state + i, nthr, E);
                      edw_st_cg<L> (state + cs + i, nthr, H);
                    }
                }
              else
                edw_add_front<L, SOLO, S, AR> (g, X, Y, Z, T, e, state + i,
                                               nthr, neg, E, F, Gg, H, N, N2,
                                               np0);
              edw_out<L, SOLO, S, AR> (g, E, F, Gg, H, X, Y, Z, T,
                                       add && j + 1 == nd, N, np0);
            }
        }
      else
        {
#pragma unroll 1
          for (uint32_t j = 0; j < nd; j++)
            edw_dbl<L, SOLO, A, AR> (g, X, Y, Z, T, add && j + 1 == nd, N, N2,
                                     N4, np0);
          if (add)
            edw_add<L, SOLO, A, AFF, false, false, AR> (g, X, Y, Z, T, e, nthr,
                                                        neg, N, N2, np0);
        }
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
#ifndef GPU_NO_EDW_SP
  if constexpr (SOLO && L >= 2)
    {
      f->sp[0][0] = edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<-1, 0> >;
      f->sp[0][1] = edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<-1, 1> >;
      f->sp[1][0] = edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<1, 0> >;
      f->sp[1][1] = edw_stage1_kernel<L, true, -1, true, gpu_sp_ar<1, 1> >;
    }
#endif
  f->build = edw_build_kernel<L, SOLO, -1, false, false>;
  f->tree = edw_tree_kernel<L, SOLO>;
  f->norm = edw_norm_kernel<L, SOLO, -1>;
}

#endif /* _GPU_EDW_KERNEL_CUH */
