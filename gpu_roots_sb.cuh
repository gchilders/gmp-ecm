/* gpu_roots_sb.cuh: the schoolbook kernels of the roots of F and G
   (gpu_roots.cu): curve arithmetic on gpu_mont.cuh products, for groups
   of TPI = 2 .. 32 threads, wide groups (64, 128) and, compiled in
   gpu_roots_solo.cu, one thread per instance ("solo").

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

#ifndef _GPU_ROOTS_SB_CUH
#define _GPU_ROOTS_SB_CUH

#include <stdint.h>
#include "gpu_common.cuh"
#include "gpu_mont.cuh"

/* kernels for L up to this (dev builds instantiate fewer) */
#ifndef GPU_ROOTS_MAX_L
#define GPU_ROOTS_MAX_L 24
#endif

/* steps or digits per launch */
#define RT_SLICE 32

/* per-curve constants (Montgomery form, contiguous numbers of n limbs) */
enum { RC_A, RC_D, RC_C1, RC_C2, RC_C3, RC_PX, RC_PY, RC_PZ, RC_PT,
       RC_COUNT };

/* modes of rt_vec_kernel */
enum { RV_UP, RV_DOWN, RV_FINAL };

/* Solo: one thread per instance (rt_sgroup, a one-lane gm_group), the
   products of gpu_mont.cuh's SOLO forms, N and 2N from constant memory
   (every instance has the same N; set by gpu_roots_solo_modulus) so that
   they cost no registers, and the additions of the progressions with the
   second point read from memory as needed (rt_add_lean).  Instances need
   no common trip counts: padding instances stop at once. */
struct rt_sgroup : gm_group {};
template<class G> struct rt_solo_of { static constexpr bool value = false; };
template<> struct rt_solo_of<rt_sgroup> { static constexpr bool value = true; };
#define RT_SOLO (rt_solo_of<G>::value)
#define RT_SOLO_MAX_L 32
/* N at 0, 2N at RT_SOLO_MAX_L */
static __constant__ uint32_t rt_cN[2 * RT_SOLO_MAX_L];

/* the modulus N and 2N of an instance: in registers (loaded from NG), or
   for solo the constant ones */
template<int L, bool SOLO>
struct rt_mod {
  uint32_t N[L], N2[L];
  template<class G>
  GM_DEV rt_mod (const G &g, const uint32_t * __restrict__ Ng, uint32_t off)
  {
#pragma unroll
    for (int k = 0; k < L; k++)
      N[k] = Ng[off + k];
    gm_dbl<L, false> (g, N2, N);
  }
  GM_DEV const uint32_t (&n () const)[L] { return N; }
  GM_DEV const uint32_t (&n2 () const)[L] { return N2; }
};

template<int L>
struct rt_mod<L, true> {
  static_assert (L <= RT_SOLO_MAX_L, "solo L");
  template<class G>
  GM_DEV rt_mod (const G &, const uint32_t * __restrict__, uint32_t) {}
  GM_DEV const uint32_t (&n () const)[L]
  { return *reinterpret_cast<const uint32_t (*)[L]> (rt_cN); }
  GM_DEV const uint32_t (&n2 () const)[L]
  { return *reinterpret_cast<const uint32_t (*)[L]> (rt_cN + RT_SOLO_MAX_L); }
};

template<int L>
struct rt_pt {
  uint32_t X[L], Y[L], Z[L], T[L];
};

/* contiguous numbers: number I at I n, this lane's limbs at OFF */
template<int L>
GM_DEV void
rt_cload (uint32_t (&x)[L], const uint32_t * __restrict__ buf, size_t i,
          uint32_t n, uint32_t off)
{
  const uint32_t *p = buf + i * n + off;
#pragma unroll
  for (int k = 0; k < L; k++)
    x[k] = p[k];
}

template<int L>
GM_DEV void
rt_cstore (uint32_t * __restrict__ buf, const uint32_t (&x)[L], size_t i,
           uint32_t n, uint32_t off)
{
  uint32_t *p = buf + i * n + off;
#pragma unroll
  for (int k = 0; k < L; k++)
    p[k] = x[k];
}

/* a point is four numbers I .. I+3 */
template<int L>
GM_DEV void
rt_cload_pt (rt_pt<L> &p, const uint32_t * __restrict__ buf, size_t i,
             uint32_t n, uint32_t off)
{
  rt_cload<L> (p.X, buf, i, n, off);
  rt_cload<L> (p.Y, buf, i + 1, n, off);
  rt_cload<L> (p.Z, buf, i + 2, n, off);
  rt_cload<L> (p.T, buf, i + 3, n, off);
}

template<int L>
GM_DEV void
rt_cstore_pt (uint32_t * __restrict__ buf, const rt_pt<L> &p, size_t i,
              uint32_t n, uint32_t off)
{
  rt_cstore<L> (buf, p.X, i, n, off);
  rt_cstore<L> (buf, p.Y, i + 1, n, off);
  rt_cstore<L> (buf, p.Z, i + 2, n, off);
  rt_cstore<L> (buf, p.T, i + 3, n, off);
}

/* interleaved numbers (the progression tables): limb k of number S of
   thread column C (of T) at (S L + k) T + C, so that warps load whole
   lines.  BLK (the solo kernels): columns in blocks of 32, a block's
   numbers one after the other, limb k of number S of column C at
   ((C / 32 T + S) L + k) 32 + C % 32 with T the numbers per column, so
   that the limbs are at constant offsets (no address registers). */
template<int L, bool BLK>
GM_DEV size_t
rt_iidx (size_t s, uint32_t T, uint32_t c)
{
  if (BLK)
    return (((size_t) (c >> 5) * T + s) * L) * 32 + (c & 31);
  return s * L * T + c;
}

template<int L, bool BLK = false>
GM_DEV void
rt_iload (uint32_t (&x)[L], const uint32_t * __restrict__ buf, size_t s,
          uint32_t T, uint32_t c)
{
  const uint32_t *p = buf + rt_iidx<L, BLK> (s, T, c);
#pragma unroll
  for (int k = 0; k < L; k++)
    x[k] = p[(size_t) k * (BLK ? 32 : T)];
}

template<int L, bool BLK = false>
GM_DEV void
rt_istore (uint32_t * __restrict__ buf, const uint32_t (&x)[L], size_t s,
           uint32_t T, uint32_t c)
{
  uint32_t *p = buf + rt_iidx<L, BLK> (s, T, c);
#pragma unroll
  for (int k = 0; k < L; k++)
    p[(size_t) k * (BLK ? 32 : T)] = x[k];
}

template<int L, bool BLK = false>
GM_DEV void
rt_iload_pt (rt_pt<L> &p, const uint32_t * __restrict__ buf, size_t s,
             uint32_t T, uint32_t c)
{
  rt_iload<L, BLK> (p.X, buf, s, T, c);
  rt_iload<L, BLK> (p.Y, buf, s + 1, T, c);
  rt_iload<L, BLK> (p.Z, buf, s + 2, T, c);
  rt_iload<L, BLK> (p.T, buf, s + 3, T, c);
}

template<int L, bool BLK = false>
GM_DEV void
rt_istore_pt (uint32_t * __restrict__ buf, const rt_pt<L> &p, size_t s,
              uint32_t T, uint32_t c)
{
  rt_istore<L, BLK> (buf, p.X, s, T, c);
  rt_istore<L, BLK> (buf, p.Y, s + 1, T, c);
  rt_istore<L, BLK> (buf, p.Z, s + 2, T, c);
  rt_istore<L, BLK> (buf, p.T, s + 3, T, c);
}

template<int L>
GM_DEV void
rt_copy_pt (rt_pt<L> &r, const rt_pt<L> &a)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      r.X[k] = a.X[k];
      r.Y[k] = a.Y[k];
      r.Z[k] = a.Z[k];
      r.T[k] = a.T[k];
    }
}

/* the identity (0 : 1 : 1 : 0); ONEG is R mod N */
template<int L>
GM_DEV void
rt_identity (rt_pt<L> &p, const uint32_t * __restrict__ oneg, uint32_t off)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      p.X[k] = 0;
      p.T[k] = 0;
      p.Y[k] = oneg[off + k];
      p.Z[k] = oneg[off + k];
    }
}

template<int L, class G>
GM_DEV void
rt_modulus (const G &g, uint32_t (&N)[L], uint32_t (&N2)[L],
            const uint32_t * __restrict__ Ng, uint32_t off)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    N[k] = Ng[off + k];
  gm_dbl<L, RT_SOLO> (g, N2, N);
}

/* r = p + q (unified: also for p = q, or either the identity), with the
   curve constants a, d of CST.  Inputs below 2N, outputs below 2N.  R may
   alias P and Q. */
template<int L, class G>
GM_DEV void
rt_add (const G &g, rt_pt<L> &r, const rt_pt<L> &p,
        const rt_pt<L> &q, const uint32_t * __restrict__ cst, uint32_t n,
        uint32_t off, const uint32_t (&N)[L], const uint32_t (&N2)[L],
        uint32_t np0)
{
  uint32_t A[L], B[L], C[L], D[L], E[L], t[L];
  gm_mul<L, RT_SOLO> (g, A, p.X, q.X, N, np0);
  gm_mul<L, RT_SOLO> (g, B, p.Y, q.Y, N, np0);
  gm_mul<L, RT_SOLO> (g, C, p.T, q.T, N, np0);
  rt_cload<L> (t, cst, RC_D, n, off);
  gm_mul<L, RT_SOLO> (g, C, C, t, N, np0);          /* C = d T1 T2 */
  gm_mul<L, RT_SOLO> (g, D, p.Z, q.Z, N, np0);
  gm_add<L, RT_SOLO> (g, E, p.X, p.Y);              /* < 4N */
  gm_add<L, RT_SOLO> (g, t, q.X, q.Y);
  gm_mul<L, RT_SOLO> (g, E, E, t, N, np0);
  gm_sub<L, RT_SOLO> (g, E, E, A, N2);
  gm_sub<L, RT_SOLO> (g, E, E, B, N2);              /* (X1+Y1)(X2+Y2)-A-B */
  rt_cload<L> (t, cst, RC_A, n, off);
  gm_mul<L, RT_SOLO> (g, A, A, t, N, np0);
  gm_sub<L, RT_SOLO> (g, t, B, A, N2);              /* H = B - a A */
  gm_add<L, RT_SOLO> (g, B, D, C);                  /* G = D + C < 4N */
  gm_sub<L, RT_SOLO> (g, D, D, C, N2);              /* F = D - C */
  gm_mul<L, RT_SOLO> (g, r.X, E, D, N, np0);
  gm_mul<L, RT_SOLO> (g, r.Y, B, t, N, np0);
  gm_mul<L, RT_SOLO> (g, r.T, E, t, N, np0);
  gm_mul<L, RT_SOLO> (g, r.Z, D, B, N, np0);
}

/* a point in memory, its coordinates X, Y, Z, T loaded by number 0 .. 3:
   contiguous numbers I .. I + 3 (rt_cload), or the interleaved point S
   of thread column C (rt_iload) */
template<int L>
struct rt_qc {
  const uint32_t *buf;
  size_t i;
  uint32_t n, off;
  GM_DEV void load (uint32_t (&x)[L], int k) const
  { rt_cload<L> (x, buf, i + k, n, off); }
};

template<int L, bool BLK>
struct rt_qi {
  const uint32_t *buf;
  size_t s;
  uint32_t T, c;
  GM_DEV void load (uint32_t (&x)[L], int k) const
  { rt_iload<L, BLK> (x, buf, s + k, T, c); }
};

/* The solo step kernel's second points through shared memory: the
   coordinates of the next point to add are copied (cp.async, no registers
   held; a plain copy below sm_80) to this thread's column of the block's buffer while the current
   addition runs.  NQ coordinates of a point fit (GPU_TPB threads, at most
   48 KB): all four up to L = 24, else X, Y, T, with Z read from global
   memory (prefetched into L2). */
template<int L>
struct rt_nq { static constexpr int value = L <= 24 ? 4 : 3; };

/* the buffer slot of coordinate K (X, Y, Z, T = 0 .. 3), or -1 */
template<int L>
GM_DEV constexpr int
rt_qslot (int k)
{
  return rt_nq<L>::value == 4 ? k : k == 3 ? 2 : k == 2 ? -1 : k;
}

#define RT_STAGE_BYTES(L) ((size_t) rt_nq<L>::value * (L) * GPU_TPB * 4)

GM_DEV void
rt_stage_wait ()
{
#if __CUDA_ARCH__ >= 800
  asm volatile ("cp.async.wait_all;" ::: "memory");
#endif
}

/* start the copy of the (blocked) point at number S of column C */
template<int L>
GM_DEV void
rt_stage (uint32_t *sq, const uint32_t * __restrict__ state, size_t s,
          uint32_t T, uint32_t c)
{
#pragma unroll
  for (int k = 0; k < 4; k++)
    {
      const uint32_t *p = state + rt_iidx<L, true> (s + k, T, c);
      const int slot = rt_qslot<L> (k);
#pragma unroll
      for (int j = 0; j < L; j++)
        if (slot >= 0)
          {
#if __CUDA_ARCH__ >= 800
            const unsigned sa = (unsigned) __cvta_generic_to_shared (
                sq + ((size_t) slot * L + j) * GPU_TPB + threadIdx.x);
            asm volatile ("cp.async.ca.shared.global [%0], [%1], 4;"
                          :: "r" (sa), "l" (p + (size_t) j * 32) : "memory");
#else
            /* no cp.async below sm_80: a plain copy (each thread reads
               back only its own column, so no barrier is needed) */
            sq[((size_t) slot * L + j) * GPU_TPB + threadIdx.x]
              = p[(size_t) j * 32];
#endif
          }
        else
          asm volatile ("prefetch.global.L2 [%0];"
                        :: "l" (p + (size_t) j * 32));
    }
#if __CUDA_ARCH__ >= 800
  asm volatile ("cp.async.commit_group;" ::: "memory");
#endif
}

/* a staged point: the buffered coordinates from shared memory, the
   others (Z for L > 24) from STATE */
template<int L>
struct rt_qs {
  const uint32_t *sq;
  const uint32_t *state;
  size_t s;
  uint32_t T, c;
  GM_DEV void load (uint32_t (&x)[L], int k) const
  {
    const int slot = rt_qslot<L> (k);
    if (slot >= 0)
      {
#pragma unroll
        for (int j = 0; j < L; j++)
          x[j] = sq[((size_t) slot * L + j) * GPU_TPB + threadIdx.x];
      }
    else
      rt_iload<L, true> (x, state, s + k, T, c);
  }
};

/* p = p + q as rt_add (the same products and bounds), with Q's
   coordinates loaded when needed (twice for X and Y): two numbers of
   scratch beside P, for the register budget of solo instances; AFTER ()
   once Q is no longer needed */
struct rt_nop { GM_DEV void operator() () const {} };

template<int L, class G, class Q, class AFTER = rt_nop>
GM_DEV void
rt_add_lean (const G &g, rt_pt<L> &p, const Q &q,
             const uint32_t * __restrict__ cst, uint32_t n, uint32_t off,
             const uint32_t (&N)[L], const uint32_t (&N2)[L], uint32_t np0,
             AFTER after = AFTER ())
{
  uint32_t A[L], t[L];
  q.load (t, 0);
  q.load (A, 1);
  gm_add<L, RT_SOLO> (g, t, t, A);                /* X2 + Y2 < 4N */
  gm_add<L, RT_SOLO> (g, A, p.X, p.Y);            /* X1 + Y1 < 4N */
  gm_mul<L, RT_SOLO> (g, A, A, t, N, np0);
  q.load (t, 0);
  gm_mul<L, RT_SOLO> (g, p.X, p.X, t, N, np0);    /* X1 X2 */
  q.load (t, 1);
  gm_mul<L, RT_SOLO> (g, p.Y, p.Y, t, N, np0);    /* B = Y1 Y2 */
  gm_sub<L, RT_SOLO> (g, A, A, p.X, N2);
  gm_sub<L, RT_SOLO> (g, A, A, p.Y, N2);          /* E */
  q.load (t, 3);
  gm_mul<L, RT_SOLO> (g, p.T, p.T, t, N, np0);
  rt_cload<L> (t, cst, RC_D, n, off);
  gm_mul<L, RT_SOLO> (g, p.T, p.T, t, N, np0);    /* C = d T1 T2 */
  q.load (t, 2);
  gm_mul<L, RT_SOLO> (g, p.Z, p.Z, t, N, np0);    /* D = Z1 Z2 */
  after ();                                       /* Q read */
  rt_cload<L> (t, cst, RC_A, n, off);
  gm_mul<L, RT_SOLO> (g, p.X, p.X, t, N, np0);    /* a X1 X2 */
  gm_sub<L, RT_SOLO> (g, p.X, p.Y, p.X, N2);      /* H = B - a A */
  gm_add<L, RT_SOLO> (g, p.Y, p.Z, p.T);          /* G = D + C < 4N */
  gm_sub<L, RT_SOLO> (g, p.Z, p.Z, p.T, N2);      /* F = D - C */
  gm_mul<L, RT_SOLO> (g, t, A, p.Z, N, np0);      /* X3 = E F */
  gm_mul<L, RT_SOLO> (g, p.T, A, p.X, N, np0);    /* T3 = E H */
  gm_mul<L, RT_SOLO> (g, A, p.Z, p.Y, N, np0);    /* Z3 = F G */
  gm_mul<L, RT_SOLO> (g, p.Y, p.Y, p.X, N, np0);  /* Y3 = G H */
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      p.X[k] = t[k];
      p.Z[k] = A[k];
    }
}

/* modes of rt_setup_kernel */
enum { RS_CHAIN, RS_FILL, RS_SCALAR, RS_TSCALAR, RS_FILLR };

/* The fixed-base tables and the starting tables of the progressions, in one
   kernel with a single addition (each inlined addition costs much compile
   time).  The point j 2^(w k) P of curve c, W[c][k][j], is at numbers
   ((c K + k) NW + j - 1) 4 of W.
   RS_CHAIN: one instance per curve: W[c][k][1] for k in [K0, K1), by
     doublings, and on the way the W[c][k-1][2^b], 0 < b < w (after the
     last digit, K1 = K, w - 1 more doublings for those of k = K - 1).
   RS_FILL: one instance per (c, k), i = c K + k: W[c][k][j] =
     W[c][k][j-1] + W[c][k][1] for 1 < j <= NW (the NTT backend's way).
   RS_FILLR: round b = K0 (0 < b < w) of the fill after RS_CHAIN, one
     addition per instance (c, k, j), 2^b < j < 2^(b+1), i = (c K + k)
     (2^b - 1) + j - 2^b - 1: W[c][k][j] = W[c][k][j - 2^b] + W[c][k][2^b].
   RS_SCALAR: one instance per (c, e), i = c E + e: digits [K0, K1) of
     |coefficient e| (base 2^w, DIG[e K + k]), added into its table point,
     negated after the last digit if SGN[e].
     Coefficient e < nr S is Delta^(e % S) of progression e / S, e = nr S
     the shared Delta^S (copied to every progression after the last
     digit).  Table point t of progression r of curve c is the interleaved
     point t (numbers 4t .. 4t+3) of thread column (c nr + r) TPI + lane, of
     TS columns.
   RS_TSCALAR: as RS_SCALAR, the tables in the layout of the team step
     (gpu_roots_team.cuh): point t of progression r of curve c is the
     interleaved point 0 of column ((c nr + r) S + t) TPI + lane, of TS =
     C nr S TPI columns (interleaved, also for solo), and Delta^S of curve
     c the contiguous numbers 4c .. 4c+3 from word 4 L TS on. */
/* the number of W where doubling IT of RS_CHAIN (digits from KSTART)
   leaves its result: W[k][1] after w of them, else W[k - 1][2^b] */
GM_DEV size_t
rt_chain_slot (size_t wc, uint32_t kstart, uint32_t it, uint32_t w,
               uint32_t nw)
{
  const uint32_t kk = kstart + it / w, b = (it + 1) % w;
  return wc + ((size_t) (b == 0 ? kk : kk - 1) * nw + (1u << b) - 1) * 4;
}

/* The setup loop's addition for large L, as a call rather than inlined.
   Inlined at L = 32, rt_setup_skernel was one function large enough that
   ptxas (CUDA 12.9, -O2 and -O3) gave it 32 registers for sm_80 only: a
   70,736-byte stack frame per thread, 173 KB of spill stores, and a launch
   that reserves that frame for every thread the GPU can hold (15.6 GB on
   an A100, which made the polynomial stage 2 run out of memory at 1000
   bits).  As a call, ptxas gives both functions 255 registers on sm_75,
   sm_80 and sm_90, a 536-600 byte frame and at most 100 bytes of spills
   (sm_75 and sm_90 inlined: about 1.3 KB and 5 KB).  P goes through
   local memory, 16 L bytes, once per addition.  Below L = 24 the addition
   stays inlined, as tuned. */
template<int L, class G>
__device__ __noinline__ void
rt_add_lean_call (const G &g, rt_pt<L> &p, const rt_qc<L> &q,
                  const uint32_t * __restrict__ cst, uint32_t n,
                  uint32_t off, const uint32_t (&N)[L],
                  const uint32_t (&N2)[L], uint32_t np0)
{
  rt_add_lean<L> (g, p, q, cst, n, off, N, N2, np0);
}

template<int L, class G>
__device__ __forceinline__ void
rt_setup_body (const G &g, uint32_t tpi, int mode, uint32_t count,
                 const uint32_t * __restrict__ cst, uint32_t * __restrict__ W,
                 uint32_t K, uint32_t w, uint32_t nw, uint32_t k0,
                 uint32_t k1, uint32_t E, uint32_t nr, uint32_t S,
                 const uint8_t * __restrict__ dig,
                 const uint8_t * __restrict__ sgn,
                 uint32_t * __restrict__ state, uint32_t Ts,
                 const uint32_t * __restrict__ Ng,
                 const uint32_t * __restrict__ oneg, uint32_t np0)
{
  const uint32_t inst = (blockIdx.x * blockDim.x + threadIdx.x) / g.tpi;
  const uint32_t n = g.tpi * L, off = g.lane * L;
  const bool live = inst < count;
  const uint32_t i = live ? inst : count - 1;
  const uint32_t rb = mode == RS_FILLR ? (1u << k0) - 1 : 1;  /* 2^b - 1 */
  const uint32_t c = mode == RS_CHAIN ? i : mode == RS_FILL ? i / K
                     : mode == RS_FILLR ? i / (K * rb) : i / E;
  const bool team = mode == RS_TSCALAR;
  const rt_mod<L, RT_SOLO> M_ (g, Ng, off);
  const uint32_t (&N)[L] = M_.n ();
  const uint32_t (&N2)[L] = M_.n2 ();
  const uint32_t *cc = cst + (size_t) c * RC_COUNT * n;
  const size_t wc = (size_t) c * K * nw * 4;      /* this curve's W */
  const uint32_t TS = RT_SOLO ? 4 * (S + 1) : Ts;  /* see rt_iidx */

  rt_pt<L> acc, q;
  uint32_t iters, kstart = 0, e = 0, pt = 0, col = 0;
  bool shared = false;
  if (mode == RS_CHAIN)
    {
      if (k0 == 0)
        {
          rt_cload_pt<L> (acc, cc, RC_PX, n, off);
          if (live)
            rt_cstore_pt<L> (W, acc, wc, n, off);
          kstart = 1;
        }
      else
        {
          rt_cload_pt<L> (acc, W, wc + (size_t) (k0 - 1) * nw * 4, n, off);
          kstart = k0;
        }
      iters = (k1 > kstart ? (k1 - kstart) * w : 0) + (k1 == K ? w - 1 : 0);
    }
  else if (mode == RS_FILL)
    {
      rt_cload_pt<L> (acc, W, (size_t) i * nw * 4, n, off);
      iters = nw - 1;
    }
  else if (mode == RS_FILLR)
    {
      /* W[k][j - 2^b], then + W[k][2^b] into W[k][j] (number PT) */
      const uint32_t k = (i / rb) % K, j = rb + 2 + i % rb;
      rt_cload_pt<L> (acc, W, wc + ((size_t) k * nw + j - rb - 2) * 4, n,
                      off);
      e = (uint32_t) (wc / 4) + k * nw + rb;           /* W[k][2^b] - 1 */
      pt = (uint32_t) (wc / 4) + k * nw + j - 1;
      iters = 1;
    }
  else
    {
      e = i % E;
      shared = e == nr * S;
      const uint32_t r = shared ? 0 : e / S;
      pt = shared ? S : e % S;
      col = team ? ((c * nr + r) * S + pt) * g.tpi + g.lane
                 : (c * nr + r) * g.tpi + g.lane;
      if (k0 == 0)
        rt_identity<L> (acc, oneg, off);
      else if (!team)
        rt_iload_pt<L, RT_SOLO> (acc, state, (size_t) pt * 4, TS, col);
      else if (shared)
        rt_cload_pt<L> (acc, state + (size_t) 4 * L * Ts, (size_t) c * 4, n,
                        off);
      else
        rt_iload_pt<L> (acc, state, 0, Ts, col);
      iters = k1 - k0;
    }

  if constexpr (RT_SOLO)
    {
      if (!live)
        return;
      /* one inlined addition (compile time): its second point Q at
         numbers QI of W */
      for (uint32_t it = 0; it < iters; it++)
        {
          size_t qi;
          bool add = true;
          if (mode == RS_CHAIN)
            {
              /* acc + acc, the second through its result's slot */
              qi = rt_chain_slot (wc, kstart, it, w, nw);
              rt_cstore_pt<L> (W, acc, qi, n, off);
            }
          else if (mode == RS_FILL)
            qi = (size_t) i * nw * 4;
          else if (mode == RS_FILLR)
            qi = (size_t) e * 4;
          else
            {
              /* digits 0 add the identity: skipped (the same point up to
                 a projective factor) */
              uint32_t k = k0 + it, d = dig[(size_t) e * K + k];
              add = d != 0;
              qi = wc + ((size_t) k * nw + (d != 0 ? d - 1 : 0)) * 4;
            }
          if (add)
            {
              if constexpr (L >= 24)
                rt_add_lean_call<L> (g, acc, rt_qc<L> { W, qi, n, off }, cc,
                                     n, off, N, N2, np0);
              else
                rt_add_lean<L> (g, acc, rt_qc<L> { W, qi, n, off }, cc, n,
                                off, N, N2, np0);
            }
          if (mode == RS_CHAIN)
            rt_cstore_pt<L> (W, acc, qi, n, off);
          if (mode == RS_FILL)
            rt_cstore_pt<L> (W, acc, ((size_t) i * nw + it + 1) * 4, n, off);
          if (mode == RS_FILLR)
            rt_cstore_pt<L> (W, acc, (size_t) pt * 4, n, off);
        }
    }
  else
  for (uint32_t it = 0; it < iters; it++)
    {
      if (mode == RS_CHAIN)
        rt_copy_pt<L> (q, acc);
      else if (mode == RS_FILL)
        rt_cload_pt<L> (q, W, (size_t) i * nw * 4, n, off);
      else if (mode == RS_FILLR)
        rt_cload_pt<L> (q, W, (size_t) e * 4, n, off);
      else
        {
          uint32_t k = k0 + it, d = dig[(size_t) e * K + k];
          if (d != 0)
            rt_cload_pt<L> (q, W, wc + ((size_t) k * nw + d - 1) * 4, n, off);
          else
            rt_identity<L> (q, oneg, off);
        }
      rt_add<L> (g, acc, acc, q, cc, n, off, N, N2, np0);
      if (live && mode == RS_CHAIN)
        rt_cstore_pt<L> (W, acc, rt_chain_slot (wc, kstart, it, w, nw), n,
                         off);
      if (live && mode == RS_FILL)
        rt_cstore_pt<L> (W, acc, ((size_t) i * nw + it + 1) * 4, n, off);
      if (live && mode == RS_FILLR)
        rt_cstore_pt<L> (W, acc, (size_t) pt * 4, n, off);
    }

  if ((mode == RS_SCALAR || team) && k1 == K)
    {
      /* -(X : Y : Z : T) = (-X : Y : Z : -T) */
      uint32_t zero[L];
#pragma unroll
      for (int k = 0; k < L; k++)
        zero[k] = 0;
      gm_sub<L, RT_SOLO> (g, q.X, zero, acc.X, N2);
      gm_sub<L, RT_SOLO> (g, q.T, zero, acc.T, N2);
      if (sgn[e])
#pragma unroll
        for (int k = 0; k < L; k++)
          {
            acc.X[k] = q.X[k];
            acc.T[k] = q.T[k];
          }
    }
  if (live && team)
    {
      if (shared)
        rt_cstore_pt<L> (state + (size_t) 4 * L * Ts, acc, (size_t) c * 4, n,
                         off);
      else
        rt_istore_pt<L> (state, acc, 0, Ts, col);
    }
  if (live && mode == RS_SCALAR)
    {
      rt_istore_pt<L, RT_SOLO> (state, acc, (size_t) pt * 4, TS, col);
      if (shared && k1 == K)
        for (uint32_t rr = 1; rr < nr; rr++)
          rt_istore_pt<L, RT_SOLO> (state, acc, (size_t) S * 4, TS,
                           (c * nr + rr) * g.tpi + g.lane);
    }
}

template<int L>
__global__ void
rt_setup_kernel (uint32_t tpi, int mode, uint32_t count,
                 const uint32_t * __restrict__ cst, uint32_t * __restrict__ W,
                 uint32_t K, uint32_t w, uint32_t nw, uint32_t k0,
                 uint32_t k1, uint32_t E, uint32_t nr, uint32_t S,
                 const uint8_t * __restrict__ dig,
                 const uint8_t * __restrict__ sgn,
                 uint32_t * __restrict__ state, uint32_t Ts,
                 const uint32_t * __restrict__ Ng,
                 const uint32_t * __restrict__ oneg, uint32_t np0)
{
  gm_group g;
  g.init (tpi);
  rt_setup_body<L> (g, tpi, mode, count, cst, W, K, w, nw, k0, k1, E, nr, S, dig, sgn, state, Ts, Ng, oneg, np0);
}

/* the same with a wide group (64 or 128 threads per instance) */
template<int L>
__global__ void
rt_setup_wkernel (uint32_t tpi, int mode, uint32_t count,
                 const uint32_t * __restrict__ cst, uint32_t * __restrict__ W,
                 uint32_t K, uint32_t w, uint32_t nw, uint32_t k0,
                 uint32_t k1, uint32_t E, uint32_t nr, uint32_t S,
                 const uint8_t * __restrict__ dig,
                 const uint8_t * __restrict__ sgn,
                 uint32_t * __restrict__ state, uint32_t Ts,
                 const uint32_t * __restrict__ Ng,
                 const uint32_t * __restrict__ oneg, uint32_t np0)
{
  __shared__ uint32_t smem[GM_WSHARED_WORDS (GPU_TPB, L)];
  gm_wgroup g;
  g.init (tpi, smem, L);
  rt_setup_body<L> (g, tpi, mode, count, cst, W, K, w, nw, k0, k1, E, nr, S, dig, sgn, state, Ts, Ng, oneg, np0);
}

/* Steps IT in [IT0, IT1) of all progressions (one instance per (curve c,
   progression r), C nr of them; the state is interleaved over this
   launch's threads).  Step IT emits the root of fd[0] (unless its slot is
   outside the roots wanted now), then moves the table on.
   F (SLOTS != NULL): step n = IT, slot SLOTS[n nr + r] (-1: none).
   G: the roots [BASE, BASE + dF); progression r has root numbers r + n nr,
   so its steps n in [nlo, nhi) are the ones in range, n = nlo + IT; the
   state of an instance with no more steps is not updated. */
template<int L, class G>
__device__ __forceinline__ void
rt_step_body (const G &g, uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
                uint32_t * __restrict__ state,
                const uint32_t * __restrict__ cst,
                const int32_t * __restrict__ slots, uint64_t base,
                uint32_t dF, uint32_t it0, uint32_t it1,
                uint32_t * __restrict__ num, uint32_t * __restrict__ den,
                const uint32_t * __restrict__ Ng, uint32_t np0)
{
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t T = gridDim.x * blockDim.x;
  const uint32_t TT = RT_SOLO ? 4 * (S + 1) : T;   /* see rt_iidx */
  const uint32_t inst = t / g.tpi;
  const uint32_t n = g.tpi * L, off = g.lane * L;
  const bool live = inst < ninst;
  const uint32_t i = live ? inst : ninst - 1;
  const uint32_t c = i / nr, r = i % nr;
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

  /* solo: the table is updated from the top down (rt_coeffs DESC): fd[t]
     += fd[t+1] for t = S-1 .. 0, fd[t+1] already the new one, so the sum
     stays in registers and is the first point of the next addition; the
     new fd[0] is the next step's root.  Groups: from the bottom up, fd[t]
     += old fd[t+1] for t = 0 .. S-1. */
  rt_pt<L> cur, nxt;
  if constexpr (RT_SOLO)
    {
      if (!live)
        return;
    }
  rt_iload_pt<L, RT_SOLO> (cur, state, 0, TT, t);
  uint32_t *sq = NULL;
  if constexpr (RT_SOLO)
    {
      extern __shared__ uint32_t rt_smem[];
      sq = rt_smem;
      rt_stage<L> (sq, state, (size_t) (S - 1) * 4, TT, t);
    }
  for (uint32_t it = it0; it < it1; it++)
    {
      bool act;
      int64_t slot;
      if (slots != NULL)
        {
          act = live;
          slot = slots[(size_t) it * nr + r];
        }
      else
        {
          int64_t nn = nlo + it;
          act = live && nn < nhi;
          slot = (int64_t) r + nn * nr - (int64_t) base;
        }
      const bool emit = act && slot >= 0 && slot < dF;
      const size_t o = (size_t) c * dF + (emit ? slot : 0);

      {
        /* numerator (3 + A) Z + (3 - A) Y < 4N, denominator 3g (Z - Y) */
        uint32_t u[L], v[L];
        rt_cload<L> (v, cc, RC_C1, n, off);
        gm_mul<L, RT_SOLO> (g, u, cur.Z, v, N, np0);
        rt_cload<L> (v, cc, RC_C2, n, off);
        gm_mul<L, RT_SOLO> (g, v, cur.Y, v, N, np0);
        gm_add<L, RT_SOLO> (g, u, u, v);
        if (emit)
          rt_cstore<L> (num, u, o, n, off);
        gm_sub<L, RT_SOLO> (g, u, cur.Z, cur.Y, N2);
        rt_cload<L> (v, cc, RC_C3, n, off);
        gm_mul<L, RT_SOLO> (g, u, u, v, N, np0);
        if (emit)
          rt_cstore<L> (den, u, o, n, off);
      }
      if constexpr (RT_SOLO)
        {
          /* the second point of each addition comes through shared
             memory (rt_stage), the next one's copy started as soon as
             this one's is read */
          if (!act)
            break;
          rt_iload_pt<L, true> (cur, state, (size_t) S * 4, TT, t);
          for (uint32_t s = S; s-- > 0;)
            {
              rt_stage_wait ();
              const bool more = s > 0 || it + 1 < it1;
              const size_t next = (size_t) (s > 0 ? s - 1 : S - 1) * 4;
              /* the next point is fd[s] itself when S = 1: copied after
                 this addition's result is stored */
              const bool late = S == 1;
              rt_add_lean<L> (g, cur, rt_qs<L> { sq, state, (size_t) s * 4,
                                                 TT, t },
                              cc, n, off, N, N2, np0,
                              [&] { if (more && !late)
                                      rt_stage<L> (sq, state, next, TT, t); });
              rt_istore_pt<L, true> (state, cur, (size_t) s * 4, TT, t);
              if (more && late)
                rt_stage<L> (sq, state, next, TT, t);
            }
        }
      else
        {
          /* bottom up (rt_coeffs !DESC; measured 2 % faster here) */
          for (uint32_t s = 0; s < S; s++)
            {
              rt_iload_pt<L> (nxt, state, (size_t) (s + 1) * 4, T, t);
              rt_add<L> (g, cur, cur, nxt, cc, n, off, N, N2, np0);
              if (act)
                rt_istore_pt<L> (state, cur, (size_t) s * 4, T, t);
              rt_copy_pt<L> (cur, nxt);
            }
          rt_iload_pt<L> (cur, state, 0, T, t);
        }
    }
  if constexpr (RT_SOLO)
    rt_stage_wait ();
}

template<int L>
__global__ void
rt_step_kernel (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
                uint32_t * __restrict__ state,
                const uint32_t * __restrict__ cst,
                const int32_t * __restrict__ slots, uint64_t base,
                uint32_t dF, uint32_t it0, uint32_t it1,
                uint32_t * __restrict__ num, uint32_t * __restrict__ den,
                const uint32_t * __restrict__ Ng, uint32_t np0)
{
  gm_group g;
  g.init (tpi);
  rt_step_body<L> (g, tpi, ninst, nr, S, state, cst, slots, base, dF, it0, it1, num, den, Ng, np0);
}

/* the same with a wide group (64 or 128 threads per instance) */
template<int L>
__global__ void
rt_step_wkernel (uint32_t tpi, uint32_t ninst, uint32_t nr, uint32_t S,
                uint32_t * __restrict__ state,
                const uint32_t * __restrict__ cst,
                const int32_t * __restrict__ slots, uint64_t base,
                uint32_t dF, uint32_t it0, uint32_t it1,
                uint32_t * __restrict__ num, uint32_t * __restrict__ den,
                const uint32_t * __restrict__ Ng, uint32_t np0)
{
  __shared__ uint32_t smem[GM_WSHARED_WORDS (GPU_TPB, L)];
  gm_wgroup g;
  g.init (tpi, smem, L);
  rt_step_body<L> (g, tpi, ninst, nr, S, state, cst, slots, base, dF, it0, it1, num, den, Ng, np0);
}

/* Elementwise products over COUNT instances i (contiguous numbers):
   RV_UP:    OUT[i] = A[2i] A[2i+1] (A[2i] if 2i+1 = NA): a tree level up;
   RV_DOWN:  A holds the inverses of the parents of level B (NA numbers):
             B[2i], B[2i+1] <- A[i] B[2i+1], A[i] B[2i], their inverses;
   RV_FINAL: OUT[i] (NL limbs) = A[i] B[i] / R: numerator times inverse,
             out of Montgomery form. */
template<int L, class G>
__device__ __forceinline__ void
rt_vec_body (const G &g, uint32_t tpi, int mode, uint64_t count,
               const uint32_t * __restrict__ a, uint64_t na,
               uint32_t * __restrict__ b, uint32_t * __restrict__ out,
               uint32_t nl, const uint32_t * __restrict__ Ng,
               const uint32_t * __restrict__ oneg, uint32_t np0)
{
  const uint64_t inst = ((uint64_t) blockIdx.x * blockDim.x + threadIdx.x)
                        / g.tpi;
  const uint32_t n = g.tpi * L, off = g.lane * L;
  const bool live = inst < count;
  const uint64_t i = live ? inst : count - 1;
  const rt_mod<L, RT_SOLO> M_ (g, Ng, off);
  const uint32_t (&N)[L] = M_.n ();
  const uint32_t (&N2)[L] = M_.n2 ();

  uint32_t x[L], y[L];
  if (mode == RV_UP)
    {
      rt_cload<L> (x, a, 2 * i, n, off);
      if (2 * i + 1 < na)
        rt_cload<L> (y, a, 2 * i + 1, n, off);
      else
        rt_cload<L> (y, oneg, 0, n, off);
      gm_mul<L, RT_SOLO> (g, x, x, y, N, np0);
      if (live)
        rt_cstore<L> (out, x, i, n, off);
    }
  else if (mode == RV_DOWN)
    {
      uint32_t p[L];
      rt_cload<L> (p, a, i, n, off);
      rt_cload<L> (x, b, 2 * i, n, off);
      if (2 * i + 1 < na)
        rt_cload<L> (y, b, 2 * i + 1, n, off);
      else
        rt_cload<L> (y, oneg, 0, n, off);
      gm_mul<L, RT_SOLO> (g, y, p, y, N, np0);
      gm_mul<L, RT_SOLO> (g, x, p, x, N, np0);
      if (live)
        {
          rt_cstore<L> (b, y, 2 * i, n, off);
          if (2 * i + 1 < na)
            rt_cstore<L> (b, x, 2 * i + 1, n, off);
        }
    }
  else
    {
      rt_cload<L> (x, a, i, n, off);
      rt_cload<L> (y, b, i, n, off);
      gm_mul<L, RT_SOLO> (g, x, x, y, N, np0);
#pragma unroll
      for (int k = 0; k < L; k++)
        y[k] = off + k == 0;
      gm_mul<L, RT_SOLO> (g, x, x, y, N, np0);
      if (live)
#pragma unroll
        for (int k = 0; k < L; k++)
          if (off + k < nl)
            out[i * nl + off + k] = x[k];
    }
}

template<int L>
__global__ void
rt_vec_kernel (uint32_t tpi, int mode, uint64_t count,
               const uint32_t * __restrict__ a, uint64_t na,
               uint32_t * __restrict__ b, uint32_t * __restrict__ out,
               uint32_t nl, const uint32_t * __restrict__ Ng,
               const uint32_t * __restrict__ oneg, uint32_t np0)
{
  gm_group g;
  g.init (tpi);
  rt_vec_body<L> (g, tpi, mode, count, a, na, b, out, nl, Ng, oneg, np0);
}

/* the same with a wide group (64 or 128 threads per instance) */
template<int L>
__global__ void
rt_vec_wkernel (uint32_t tpi, int mode, uint64_t count,
               const uint32_t * __restrict__ a, uint64_t na,
               uint32_t * __restrict__ b, uint32_t * __restrict__ out,
               uint32_t nl, const uint32_t * __restrict__ Ng,
               const uint32_t * __restrict__ oneg, uint32_t np0)
{
  __shared__ uint32_t smem[GM_WSHARED_WORDS (GPU_TPB, L)];
  gm_wgroup g;
  g.init (tpi, smem, L);
  rt_vec_body<L> (g, tpi, mode, count, a, na, b, out, nl, Ng, oneg, np0);
}

/* number I (NL limbs, plain, below 2N) into this lane's L limbs */
template<int L>
GM_DEV void
rt_nload (uint32_t (&x)[L], const uint32_t * __restrict__ buf, size_t i,
          uint32_t nl, uint32_t off)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    x[k] = off + k < nl ? buf[i * nl + off + k] : 0;
}

/* One level of a product tree in Z/N (plain numbers of NL limbs below 2N):
   the nodes x^d + A, x^d + B of IN (D numbers each, node pairs side by
   side) give x^2d + C, C the 2D numbers at the same place in OUT:
     C_k = sum_(i + j = k) a_i b_j + (a_(k-d) + b_(k-d) if k >= d).
   One instance per output number (COUNT of them); every instance runs all
   D products i (with b_j = 0 out of range: a warp's lanes must run the
   same products).  The sum is of Montgomery products a_i b_j / R, so it is
   multiplied by R^2 / R at the end (R2G: R^2 mod N). */
template<int L, class G>
__device__ __forceinline__ void
rt_tree_body (const G &g, uint32_t tpi, uint64_t count, uint32_t d,
                const uint32_t * __restrict__ in, uint32_t * __restrict__ out,
                uint32_t nl, const uint32_t * __restrict__ Ng,
                const uint32_t * __restrict__ R2g, uint32_t np0)
{
  const uint64_t inst = ((uint64_t) blockIdx.x * blockDim.x + threadIdx.x)
                        / g.tpi;
  const uint32_t off = g.lane * L;
  const bool live = inst < count;
  const uint64_t o = live ? inst : count - 1;
  const rt_mod<L, RT_SOLO> M_ (g, Ng, off);
  const uint32_t (&N)[L] = M_.n ();
  const uint32_t (&N2)[L] = M_.n2 ();
  const uint64_t pair = o / (2 * d);
  const int64_t k = (int64_t) (o % (2 * d));
  const uint32_t *A = in + pair * 2 * d * nl, *Bp = A + (size_t) d * nl;

  uint32_t acc[L], x[L], y[L];
#pragma unroll
  for (int t = 0; t < L; t++)
    acc[t] = 0;
  /* solo instances run only the products with both factors in range */
  const uint32_t ilo = RT_SOLO && k >= d ? (uint32_t) (k - d + 1) : 0;
  const uint32_t ihi = RT_SOLO && k < d ? (uint32_t) k + 1 : d;
  for (uint32_t i = ilo; i < ihi; i++)
    {
      const int64_t j = k - i;
      rt_nload<L> (x, A, i, nl, off);
      if (j >= 0 && j < d)
        rt_nload<L> (y, Bp, (size_t) j, nl, off);
      else
#pragma unroll
        for (int t = 0; t < L; t++)
          y[t] = 0;
      gm_mul<L, RT_SOLO> (g, x, x, y, N, np0);
      gm_add<L, RT_SOLO> (g, acc, acc, x);
      gm_sub<L, RT_SOLO> (g, acc, acc, N2, N2);     /* below 2N */
    }
#pragma unroll
  for (int t = 0; t < L; t++)
    y[t] = R2g[off + t];
  gm_mul<L, RT_SOLO> (g, acc, acc, y, N, np0);
  /* + a_(k-d) + b_(k-d) */
  if (k >= d)
    {
      rt_nload<L> (x, A, (size_t) (k - d), nl, off);
      rt_nload<L> (y, Bp, (size_t) (k - d), nl, off);
    }
  else
#pragma unroll
    for (int t = 0; t < L; t++)
      x[t] = y[t] = 0;
  gm_add<L, RT_SOLO> (g, acc, acc, x);
  gm_sub<L, RT_SOLO> (g, acc, acc, N2, N2);
  gm_add<L, RT_SOLO> (g, acc, acc, y);
  gm_sub<L, RT_SOLO> (g, acc, acc, N2, N2);
  if (live)
#pragma unroll
    for (int t = 0; t < L; t++)
      if (off + t < nl)
        out[o * nl + off + t] = acc[t];
}

template<int L>
__global__ void
rt_tree_kernel (uint32_t tpi, uint64_t count, uint32_t d,
                const uint32_t * __restrict__ in, uint32_t * __restrict__ out,
                uint32_t nl, const uint32_t * __restrict__ Ng,
                const uint32_t * __restrict__ R2g, uint32_t np0)
{
  gm_group g;
  g.init (tpi);
  rt_tree_body<L> (g, tpi, count, d, in, out, nl, Ng, R2g, np0);
}

/* the same with a wide group (64 or 128 threads per instance) */
template<int L>
__global__ void
rt_tree_wkernel (uint32_t tpi, uint64_t count, uint32_t d,
                const uint32_t * __restrict__ in, uint32_t * __restrict__ out,
                uint32_t nl, const uint32_t * __restrict__ Ng,
                const uint32_t * __restrict__ R2g, uint32_t np0)
{
  __shared__ uint32_t smem[GM_WSHARED_WORDS (GPU_TPB, L)];
  gm_wgroup g;
  g.init (tpi, smem, L);
  rt_tree_body<L> (g, tpi, count, d, in, out, nl, Ng, R2g, np0);
}

/* One level of the transposed evaluation in Z/N (see gpu_poly_tpeval): for
   each node (K = 2 HALF values of TV, its children L, R of degree HALF in
   TREE at the same place), the new values are
     out[i]        = sum_j R_j TV[i + j] + TV[HALF + i],
     out[HALF + i] = sum_j L_j TV[i + j] + TV[HALF + i],   i, j < HALF.
   One instance per output number (COUNT); all run HALF products. */
template<int L, class G>
__device__ __forceinline__ void
rt_mp_body (const G &g, uint32_t tpi, uint64_t count, uint32_t half,
              const uint32_t * __restrict__ tv,
              const uint32_t * __restrict__ tree, uint32_t * __restrict__ out,
              uint32_t nl, const uint32_t * __restrict__ Ng,
              const uint32_t * __restrict__ R2g, uint32_t np0)
{
  const uint64_t inst = ((uint64_t) blockIdx.x * blockDim.x + threadIdx.x)
                        / g.tpi;
  const uint32_t off = g.lane * L;
  const bool live = inst < count;
  const uint64_t o = live ? inst : count - 1;
  const rt_mod<L, RT_SOLO> M_ (g, Ng, off);
  const uint32_t (&N)[L] = M_.n ();
  const uint32_t (&N2)[L] = M_.n2 ();
  const uint64_t k = 2 * (uint64_t) half, node = o / k;
  const uint32_t r = (uint32_t) (o % k), i = r % half;
  const uint32_t *T = tv + node * k * nl;
  const uint32_t *child = tree + (node * k + (r < half ? half : 0)) * nl;

  uint32_t acc[L], x[L], y[L];
#pragma unroll
  for (int t = 0; t < L; t++)
    acc[t] = 0;
  for (uint32_t j = 0; j < half; j++)
    {
      rt_nload<L> (x, child, j, nl, off);
      rt_nload<L> (y, T, i + j, nl, off);
      gm_mul<L, RT_SOLO> (g, x, x, y, N, np0);
      gm_add<L, RT_SOLO> (g, acc, acc, x);
      gm_sub<L, RT_SOLO> (g, acc, acc, N2, N2);
    }
#pragma unroll
  for (int t = 0; t < L; t++)
    y[t] = R2g[off + t];
  gm_mul<L, RT_SOLO> (g, acc, acc, y, N, np0);
  rt_nload<L> (x, T, half + i, nl, off);
  gm_add<L, RT_SOLO> (g, acc, acc, x);
  gm_sub<L, RT_SOLO> (g, acc, acc, N2, N2);
  if (live)
#pragma unroll
    for (int t = 0; t < L; t++)
      if (off + t < nl)
        out[o * nl + off + t] = acc[t];
}

template<int L>
__global__ void
rt_mp_kernel (uint32_t tpi, uint64_t count, uint32_t half,
              const uint32_t * __restrict__ tv,
              const uint32_t * __restrict__ tree, uint32_t * __restrict__ out,
              uint32_t nl, const uint32_t * __restrict__ Ng,
              const uint32_t * __restrict__ R2g, uint32_t np0)
{
  gm_group g;
  g.init (tpi);
  rt_mp_body<L> (g, tpi, count, half, tv, tree, out, nl, Ng, R2g, np0);
}

/* the same with a wide group (64 or 128 threads per instance) */
template<int L>
__global__ void
rt_mp_wkernel (uint32_t tpi, uint64_t count, uint32_t half,
              const uint32_t * __restrict__ tv,
              const uint32_t * __restrict__ tree, uint32_t * __restrict__ out,
              uint32_t nl, const uint32_t * __restrict__ Ng,
              const uint32_t * __restrict__ R2g, uint32_t np0)
{
  __shared__ uint32_t smem[GM_WSHARED_WORDS (GPU_TPB, L)];
  gm_wgroup g;
  g.init (tpi, smem, L);
  rt_mp_body<L> (g, tpi, count, half, tv, tree, out, nl, Ng, R2g, np0);
}

/* ---- kernel table ------------------------------------------------------ */

typedef void (*rt_setup_fn) (uint32_t, int, uint32_t, const uint32_t *,
                             uint32_t *, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, const uint8_t *, const uint8_t *,
                             uint32_t *, uint32_t,
                             const uint32_t *, const uint32_t *, uint32_t);
typedef void (*rt_step_fn) (uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t *, const uint32_t *, const int32_t *,
                            uint64_t, uint32_t, uint32_t, uint32_t,
                            uint32_t *, uint32_t *, const uint32_t *,
                            uint32_t);
typedef void (*rt_vec_fn) (uint32_t, int, uint64_t, const uint32_t *,
                           uint64_t, uint32_t *, uint32_t *, uint32_t,
                           const uint32_t *, const uint32_t *, uint32_t);
typedef void (*rt_tree_fn) (uint32_t, uint64_t, uint32_t, const uint32_t *,
                            uint32_t *, uint32_t, const uint32_t *,
                            const uint32_t *, uint32_t);
typedef void (*rt_mp_fn) (uint32_t, uint64_t, uint32_t, const uint32_t *,
                          const uint32_t *, uint32_t *, uint32_t,
                          const uint32_t *, const uint32_t *, uint32_t);

/* one shape's kernels, for groups of TPI <= 32 or for wide groups */
struct rt_kset {
  rt_setup_fn setup;
  rt_step_fn step;
  rt_vec_fn vec;
  rt_tree_fn tree;
  rt_mp_fn mp;
  size_t step_smem;     /* dynamic shared memory of a step block */
  /* solo only (else NULL): the Z/N levels with lazy sums of products
     (gpu_roots_solo.cuh), for RT_LTREE_MIN <= d <= RT_ZCHUNK (one thread
     per two outputs) and half >= RT_LMP_MIN */
  rt_tree_fn ltree;
  rt_mp_fn lmp;
  /* the team step (gpu_roots_team.cuh), or NULL */
  rt_step_fn tstep;
};

/* terms of a lazy sum reduced at once (gpu_roots_solo.cuh) */
#define RT_ZCHUNK 64
/* below these the lazy kernels lose to rt_tree_body / rt_mp_body (their
   one or two Montgomery products per output against a REDC and a
   product by R^2; the levels of degree 1 and 2 are also near the DRAM
   bound): solo L = 22 in stage 2, d = 2: 1.10 against 0.97 ms */
#define RT_LTREE_MIN 4
#define RT_LMP_MIN 4

/* the launch of a Z/N tree level (COUNT outputs, nodes of degree D) or
   evaluation level (children of degree HALF) with the kernels KS of TPI
   threads per instance */
static inline void
rt_launch_tree (const rt_kset *ks, uint32_t tpi, uint64_t count, uint32_t d,
                const uint32_t *in, uint32_t *out, uint32_t nl,
                const uint32_t *Ng, const uint32_t *R2g, uint32_t np0)
{
  const uint64_t per = GPU_TPB / tpi;
  if (ks->ltree != NULL && d >= RT_LTREE_MIN && d <= RT_ZCHUNK)
    {
      const uint64_t inst = count / 2;
      ks->ltree<<<(unsigned) ((inst + per - 1) / per), GPU_TPB>>> (
          tpi, count, d, in, out, nl, Ng, R2g, np0);
    }
  else
    ks->tree<<<(unsigned) ((count + per - 1) / per), GPU_TPB>>> (
        tpi, count, d, in, out, nl, Ng, R2g, np0);
}

static inline void
rt_launch_mp (const rt_kset *ks, uint32_t tpi, uint64_t count, uint32_t half,
              const uint32_t *tv, const uint32_t *tree, uint32_t *out,
              uint32_t nl, const uint32_t *Ng, const uint32_t *R2g,
              uint32_t np0)
{
  const uint64_t per = GPU_TPB / tpi;
  (ks->lmp != NULL && half >= RT_LMP_MIN ? ks->lmp : ks->mp)
      <<<(unsigned) ((count + per - 1) / per), GPU_TPB>>> (
          tpi, count, half, tv, tree, out, nl, Ng, R2g, np0);
}

struct rt_kernels {
  rt_kset n, w;       /* narrow (TPI 2 to 32), wide (TPI 64, 128) */
};

/* gpu_roots_solo.cu: the solo kernels (setup, step, vec, tree, mp) for L limbs, or
   NULL; and N (L limbs) into their constant memory */
const rt_kset *rt_solo_kset (uint32_t L);
void rt_solo_modulus (const uint32_t *N, uint32_t L);

/* gpu_roots_team.cu: the team step kernel for groups of TPI = 2 .. 32
   threads of L limbs, or NULL */
rt_step_fn rt_team_step (uint32_t L);

#endif /* _GPU_ROOTS_SB_CUH */
