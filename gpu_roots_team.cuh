/* gpu_roots_team.cuh: the step kernel of the roots of F and G (gpu_roots.cu)
   with the table of a progression in registers: a team of S groups of TPI
   threads per progression ("team step").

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

/* The step kernels of gpu_roots_sb.cuh keep the finite-difference table of
 * a progression (S + 1 points) in memory and run its S additions one after
 * the other: per addition a point is read and one written, which on an
 * RTX 3070 makes the step about twice as slow as the additions alone.
 *
 * Here member t = 0 .. S-1 of a team (S groups of TPI lanes, side by side
 * in one warp; FLOOR (32 / (S TPI)) teams per warp, the other lanes idle)
 * holds table point fd[t] of its progression in registers for the whole
 * launch, and a step is one addition per member, all at once, bottom up:
 * fd[t] += old fd[t+1].  The old fd[t+1] is the next member's point,
 * read by warp shuffles while it is still unchanged: every lane runs the
 * same instructions, and rt_add_lean reads each coordinate of its second
 * point before the first point's same coordinate is rewritten (so the
 * neighbour's is still the old one).  The top member adds fd[S] =
 * Delta^S f P, the same for every progression of a curve, from memory
 * (one copy per curve, cached).  An instance with no step to do adds the
 * identity instead (the same point up to a projective factor).
 *
 * The root of a step is that of the old fd[0]: with W = Z - Y of it,
 *   numerator   (3 + A) Z + (3 - A) Y = C1 W + 6 Y   (member 1; < 14 N),
 *   denominator 3g (Z - Y)            = C3 W         (member 0; < 2 N),
 * the same numbers as the other step kernels, one product per member (two
 * for member 0 when S = 1).  Coefficients bottom up (rt_coeffs !DESC).
 *
 * State: point fd[t] of instance i at column (i S + t) TPI + lane of
 * TC = NINST S TPI columns (NINST = C nr instances), interleaved: limb k of
 * coordinate s at (s L + k) TC + column; then (rt_tfds) fd[S] of curve c
 * as contiguous numbers 4c .. 4c + 3 of TPI L words (fixed limb offsets:
 * a strided layout would need an address register per limb). */

#ifndef _GPU_ROOTS_TEAM_CUH
#define _GPU_ROOTS_TEAM_CUH

#include "gpu_roots_sb.cuh"

/* the offset of the fd[S] points in the team layout (words) */
GM_DEV size_t
rt_tfds (uint32_t ninst, uint32_t S, uint32_t tpi, uint32_t L)
{
  return (size_t) 4 * L * ninst * S * tpi;
}

/* V of lane SRC, every time (volatile: a common subexpression would keep
   the coordinates of the second point live through products, and spill) */
GM_DEV uint32_t
rt_shfl (uint32_t v, uint32_t src)
{
  uint32_t r;
  asm volatile ("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                : "=r" (r) : "r" (v), "r" (src));
  return r;
}

/* the second point of a member's addition: the next member's point (lane
   SRC), or for the top member fd[S] of the curve (FDS), or the
   identity (!ACT) */
template<int L>
struct rt_qt {
  const rt_pt<L> &p;
  uint32_t src;
  bool top, act;
  const uint32_t *fds;       /* fd[S] of the curve */
  const uint32_t *cc;
  uint32_t n, off;
  GM_DEV void load (uint32_t (&x)[L], int k) const
  {
    /* (a switch, not a reference to the coordinate: that would put P in
       local memory) */
#pragma unroll
    for (int j = 0; j < L; j++)
      switch (k)
        {
        case 0: x[j] = rt_shfl (p.X[j], src); break;
        case 1: x[j] = rt_shfl (p.Y[j], src); break;
        case 2: x[j] = rt_shfl (p.Z[j], src); break;
        default: x[j] = rt_shfl (p.T[j], src); break;
        }
    if (top)
      rt_cload<L> (x, fds, (size_t) k, n, off);
    if (!act)
      {
        if (k == 1 || k == 2)
          rt_cload<L> (x, cc, RC_PZ, n, off);   /* R mod N */
        else
#pragma unroll
          for (int j = 0; j < L; j++)
            x[j] = 0;
      }
  }
};

/* Steps IT in [IT0, IT1) of all progressions as rt_step_body (the same
   arguments; STATE in the team layout) */
template<int L, class G>
__device__ __forceinline__ void
rt_tstep_body (const G &g, uint32_t tpi, uint32_t ninst, uint32_t nr,
               uint32_t S, uint32_t * __restrict__ state,
               const uint32_t * __restrict__ cst,
               const int32_t * __restrict__ slots, uint64_t base,
               uint32_t dF, uint32_t it0, uint32_t it1,
               uint32_t * __restrict__ num, uint32_t * __restrict__ den,
               const uint32_t * __restrict__ Ng, uint32_t np0)
{
  const uint32_t wl = threadIdx.x & 31;
  const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t ts = S * tpi, tpw = 32 / ts;
  const uint32_t tw = wl / ts;
  const uint32_t m0 = (wl - tw * ts) / tpi;
  const uint32_t m = m0 < S ? m0 : S - 1;
  const uint32_t inst = warp * tpw + tw;
  const bool live = tw < tpw && inst < ninst;
  const uint32_t i = inst < ninst ? inst : ninst - 1;
  const uint32_t c = i / nr, r = i % nr;
  const uint32_t n = tpi * L, off = g.lane * L;
  const uint32_t Tc = ninst * S * tpi;
  const uint32_t col = (i * S + m) * tpi + g.lane;
  const uint32_t *fds = state + rt_tfds (ninst, S, tpi, L) + (size_t) c * 4 * n;
  const uint32_t src0 = (tw * ts + g.lane) & 31;      /* member 0's lane */
  const rt_mod<L, RT_SOLO> M_ (g, Ng, off);
  const uint32_t (&N)[L] = M_.n ();
  const uint32_t (&N2)[L] = M_.n2 ();
  const uint32_t *cc = cst + (size_t) c * RC_COUNT * n;

  int64_t nlo = 0, nhi = 0;
  if (slots == NULL)
    {
      int64_t lo = (int64_t) base - r, hi = (int64_t) base + dF - r;
      nlo = lo > 0 ? (lo + nr - 1) / nr : 0;
      nhi = hi > 0 ? (hi + nr - 1) / nr : 0;
    }

  rt_pt<L> p;
  rt_iload_pt<L> (p, state, 0, Tc, col);
  for (uint32_t it = it0; it < it1; it++)
    {
      bool act;
      int64_t slot;
      if (slots != NULL)
        {
          act = true;
          slot = slots[(size_t) it * nr + r];
        }
      else
        {
          int64_t nn = nlo + it;
          act = nn < nhi;
          slot = (int64_t) r + nn * nr - (int64_t) base;
        }
      const bool emit = live && act && slot >= 0 && slot < dF;
      const size_t o = (size_t) c * dF + (emit ? slot : 0);

      {
        /* the root of fd[0] (member 0's point) */
        uint32_t A[L], t[L];
#pragma unroll
        for (int j = 0; j < L; j++)
          {
            A[j] = rt_shfl (p.Z[j], src0);
            t[j] = rt_shfl (p.Y[j], src0);
          }
        gm_sub<L, RT_SOLO> (g, A, A, t, N2);            /* W = Z - Y */
        if (S == 1)
          {
            rt_cload<L> (t, cc, RC_C3, n, off);
            gm_mul<L, RT_SOLO> (g, t, A, t, N, np0);
            if (emit)
              rt_cstore<L> (den, t, o, n, off);
            rt_cload<L> (t, cc, RC_C1, n, off);
          }
        else
          rt_cload<L> (t, cc, m == 0 ? RC_C3 : RC_C1, n, off);
        gm_mul<L, RT_SOLO> (g, A, A, t, N, np0);
        if (S > 1 && m == 0 && emit)
          rt_cstore<L> (den, A, o, n, off);
#pragma unroll
        for (int j = 0; j < L; j++)
          t[j] = rt_shfl (p.Y[j], src0);
        gm_add<L, RT_SOLO> (g, t, t, t);               /* 2Y < 4N */
        gm_add<L, RT_SOLO> (g, A, A, t);
        gm_add<L, RT_SOLO> (g, A, A, t);
        gm_add<L, RT_SOLO> (g, A, A, t);               /* C1 W + 6Y < 14N */
        if ((S == 1 || m == 1) && emit)
          rt_cstore<L> (num, A, o, n, off);
      }

      rt_add_lean<L> (g, p, rt_qt<L> { p, (wl + tpi) & 31, m == S - 1, act,
                                       fds, cc, n, off },
                      cc, n, off, N, N2, np0);
    }
  if (live)
    rt_istore_pt<L> (state, p, 0, Tc, col);
}

/* lanes per warp a team step of S additions on groups of TPI uses, or 0 if
   S TPI > 32 */
static inline uint32_t
rt_team_tpw (uint32_t S, uint32_t tpi)
{
  return S * tpi <= 32 ? 32 / (S * tpi) : 0;
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_tstep_kernel (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
                 uint32_t * __restrict__ state,
                 const uint32_t * __restrict__ cst,
                 const int32_t * __restrict__ slots, uint64_t base,
                 uint32_t dF, uint32_t it0, uint32_t it1,
                 uint32_t * __restrict__ num, uint32_t * __restrict__ den,
                 const uint32_t * __restrict__ Ng, uint32_t np0)
{
  gm_group g;
  g.init (tpi);
  rt_tstep_body<L> (g, tpi, ninst, nr, S, state, cst, slots, base, dF, it0,
                    it1, num, den, Ng, np0);
}

template<int L>
__global__ void __launch_bounds__ (GPU_TPB)
rt_tstep_skernel (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
                  uint32_t * __restrict__ state,
                  const uint32_t * __restrict__ cst,
                  const int32_t * __restrict__ slots, uint64_t base,
                  uint32_t dF, uint32_t it0, uint32_t it1,
                  uint32_t * __restrict__ num, uint32_t * __restrict__ den,
                  const uint32_t * __restrict__ Ng, uint32_t np0)
{
  rt_sgroup g;
  g.init (1);
  rt_tstep_body<L> (g, 1, ninst, nr, S, state, cst, slots, base, dF, it0,
                    it1, num, den, Ng, np0);
}

#endif /* _GPU_ROOTS_TEAM_CUH */
