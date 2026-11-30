/* edw_bench.cu: speed prototype of a twisted Edwards stage 1 (solo, one
   thread per curve, L limbs) against the production -param 2 / -param 3
   Montgomery ladders (gpu_stage1_kernel.cuh), same binary, same curve
   count, back to back.  Correct arithmetic, checked against GMP; no curve
   families, no stage-2 hand-off.  Report: gpu_dev/EDW_PROTOTYPE.md.

   nvcc -O3 -arch=sm_86 -std=c++17 -I.. -DL_=21 -Xcompiler -fopenmp \
        -o edw_bench_21 edw_bench.cu ../.libs/libecm.a -lgmp -lgomp
   flock bench/.gpu.lock ./edw_bench_21 check 10000 6,8,10,12
   flock bench/.gpu.lock ./edw_bench_21 bench 3000000 6,8,10,12 [ms]

   Curves: a = -1 (-x^2 + y^2 = 1 + d x^2 y^2) and a = 1, random x, y mod
   N, d solved from them.  Scalar: s = compute_s (B1) of libecm (the batch
   product the GPU stage 1 uses), recoded once on the host into a width-w
   NAF (digits odd, |d| < 2^(w-1), at least w - 1 zeros between nonzero
   digits) shared by all curves; table of the 2^(w-2) odd multiples P, 3P,
   .. built on the GPU per curve, curve-interleaved in global memory, in
   the form that makes the addition cheapest:
     a = -1 extended: (Y-X, Y+X, 2dT, 2Z)   affine: (y-x, y+x, 2dxy)
     a = 1  extended: (X, Y, dT, Z)         affine: (x, y, dxy)
   (affine: the GPU builds the extended points, the host normalises them by
   a batched inversion; its GPU cost is estimated in the report).
   Main kernel: per op, k doublings (dbl-2008-hwcd, 3M+4S; the one before an
   addition also gives T, +1M) and one addition (add-2008-hwcd-3 for a = -1:
   7M without T3, 6M with an affine entry; add-2008-hwcd for a = 1: 8M / 7M).
   Value bounds: gpu_dev/edw_bounds.py.

   Env: CURVES (count; default = the -param 2 kernel's full-GPU count),
   TBITS (scalar bits per timing run; default from a target time). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <string>
#include <gmp.h>
#include <omp.h>
#include "gpu_stage1_kernel.cuh"

#ifndef L_
#define L_ 21
#endif
#ifndef EDW_MINB
#define EDW_MINB 1
#endif
/* 1: the entry of an op's addition is copied into shared memory with
   cp.async when its doublings start (the doublings hide the load); 0: the
   addition reads it from global memory (__ldg) */
#ifndef EDW_PREFETCH
#define EDW_PREFETCH 0
#endif
/* threads per block of edw_stage1, and 1: __syncthreads () at every op, so
   that the warps of a block stay in the same code region (doubling or
   addition) */
#ifndef EDW_TPB
#define EDW_TPB GPU_TPB
#endif
#ifndef EDW_SYNC
#define EDW_SYNC 0
#endif
/* diagnostic only (wrong results): every thread of a warp reads the entry
   of the warp's first curve, i.e. the table loads hit L1 */
#ifndef EDW_TABTEST
#define EDW_TABTEST 0
#endif

extern "C" void __ecm_compute_s (mpz_t, unsigned long, int *);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf (stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString (e_)); exit (1); } } while (0)

template<int L>
struct edw_const {
  uint32_t N[L], N2[L], N4[L], one[L];
};

/* op word: bits 16-31 doublings before the addition, bit 13 no addition,
   bit 12 negative digit, bits 0-11 table index (|digit| - 1) / 2 */
#define OP_NOADD 0x2000u
#define OP_NEG 0x1000u
#define OP_IDX 0x0fffu

typedef gm_group G;

template<int L, bool SH = false>
GM_DEV void ld_num (uint32_t (&r)[L], const uint32_t *p, uint32_t stride)
{
#pragma unroll
  for (int k = 0; k < L; k++)
    r[k] = SH ? p[(size_t) k * stride] : __ldg (p + (size_t) k * stride);
}
template<int L>
GM_DEV void st_num (uint32_t *p, uint32_t stride, const uint32_t (&r)[L])
{
#pragma unroll
  for (int k = 0; k < L; k++)
    p[(size_t) k * stride] = r[k];
}

/* doubling, dbl-2008-hwcd (= dbl-2008-bbjlp without T): 4S + 3M, + 1M for
   T when WANTT.  For a = -1 the factors F and H are both negated (F' = C -
   G, H' = A + B), which negates all four coordinates: the same point. */
template<int L, int A>
GM_DEV void edw_dbl (const G &g, uint32_t (&X)[L], uint32_t (&Y)[L],
                     uint32_t (&Z)[L], uint32_t (&T)[L], bool wantT,
                     const uint32_t (&N)[L], const uint32_t (&N2)[L],
                     const uint32_t (&N4)[L], uint32_t np0)
{
  uint32_t a[L], b[L], s[L], z[L];
  gm_sqr<L, true> (g, a, X, N, np0);           /* A = X^2 */
  gm_sqr<L, true> (g, b, Y, N, np0);           /* B = Y^2 */
  gm_add<L, true> (g, s, X, Y);
  gm_sqr<L, true> (g, s, s, N, np0);           /* (X+Y)^2 */
  gm_sqr<L, true> (g, z, Z, N, np0);           /* Z^2 */
  gm_sub<L, true> (g, s, s, a, N2);
  gm_sub<L, true> (g, s, s, b, N2);            /* E = 2XY */
  gm_dbl<L, true> (g, z, z);                   /* C = 2Z^2 */
  if constexpr (A == -1)
    {
      gm_add<L, true> (g, X, a, b);            /* H' = A + B */
      gm_sub<L, true> (g, b, b, a, N2);        /* G = B - A */
      gm_sub<L, true> (g, z, z, b, N2);        /* F' = C - G */
    }
  else
    {
      gm_sub<L, true> (g, X, a, b, N2);        /* H = A - B */
      gm_add<L, true> (g, b, a, b);            /* G = A + B */
      gm_sub<L, true> (g, z, b, z, N4);        /* F = G - C */
    }
  if (wantT)
    gm_mul<L, true> (g, T, s, X, N, np0);      /* T3 = E H */
  gm_mul<L, true> (g, Y, b, X, N, np0);        /* Y3 = G H */
  gm_mul<L, true> (g, X, s, z, N, np0);        /* X3 = E F */
  gm_mul<L, true> (g, Z, z, b, N, np0);        /* Z3 = F G */
}

/* Q += +-P_e, e = table entry (curve-interleaved, coordinate c limb k at
   e[(c L + k) stride]).  a = -1: add-2008-hwcd-3, e = (Y-X, Y+X, 2dT, 2Z)
   or affine (y-x, y+x, 2dxy) with D = 2 Z1; -P swaps e0, e1 and negates C
   (i.e. swaps F and G).  a = 1: add-2008-hwcd (unified), e = (X, Y, dT, Z)
   or (x, y, dxy); -P negates X2 and T2.  T3 only when WANTT3 (table
   build): the main loop always doubles next.  The loaded number is the
   second operand (one limb per row; ptxas streams the loads into the rows):
   as the first operand instead, L = 21 timed slower (addition at 84 / 53 %
   of the in-register product rate for affine / extended entries, against
   92 / 61 %). */
template<int L, int A, bool AFF, bool WANTT3, bool SH = false>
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
      gm_sub<L, true> (g, u, Y, X, N2);        /* Y1 - X1 */
      gm_add<L, true> (g, v, Y, X);            /* Y1 + X1 */
      ld_num<L, SH> (t, e + (neg ? cs : 0), stride);
      gm_mul<L, true> (g, X, u, t, N, np0);    /* A */
      ld_num<L, SH> (t, e + (neg ? 0 : cs), stride);
      gm_mul<L, true> (g, Y, v, t, N, np0);    /* B */
      ld_num<L, SH> (t, e + 2 * cs, stride);
      gm_mul<L, true> (g, u, T, t, N, np0);    /* C */
      if constexpr (AFF)
        gm_dbl<L, true> (g, v, Z);             /* D = 2 Z1 */
      else
        {
          ld_num<L, SH> (t, e + 3 * cs, stride);
          gm_mul<L, true> (g, v, Z, t, N, np0);  /* D */
        }
      gm_sub<L, true> (g, Z, Y, X, N2);        /* E = B - A */
      gm_add<L, true> (g, Y, Y, X);            /* H = B + A */
      if (!neg)
        {
          gm_sub<L, true> (g, X, v, u, N2);    /* F = D - C */
          gm_add<L, true> (g, v, v, u);        /* G = D + C */
        }
      else
        {
          gm_add<L, true> (g, X, v, u);
          gm_sub<L, true> (g, v, v, u, N2);
        }
      /* Z = E, X = F, v = G, Y = H */
      if (WANTT3)
        gm_mul<L, true> (g, T, Z, Y, N, np0);  /* T3 = E H */
      gm_mul<L, true> (g, u, Z, X, N, np0);    /* X3 = E F */
      gm_mul<L, true> (g, Z, X, v, N, np0);    /* Z3 = F G */
      gm_mul<L, true> (g, Y, v, Y, N, np0);    /* Y3 = G H */
#pragma unroll
      for (int k = 0; k < L; k++)
        X[k] = u[k];
    }
  else
    {
      ld_num<L, SH> (t, e, stride);
      gm_mul<L, true> (g, u, X, t, N, np0);    /* A = X1 X2 */
      gm_add<L, true> (g, X, X, Y);            /* X1 + Y1 */
      ld_num<L, SH> (t, e + cs, stride);
      gm_mul<L, true> (g, Y, Y, t, N, np0);    /* B = Y1 Y2 */
      ld_num<L, SH> (v, e, stride);
      if (!neg)
        gm_add<L, true> (g, t, t, v);          /* X2 + Y2 */
      else
        gm_sub<L, true> (g, t, t, v, N2);      /* Y2 - X2 */
      gm_mul<L, true> (g, X, X, t, N, np0);    /* P = (X1+Y1)(X2+Y2) */
      ld_num<L, SH> (t, e + 2 * cs, stride);
      gm_mul<L, true> (g, v, T, t, N, np0);    /* C = T1 dT2 */
      if constexpr (!AFF)
        {
          ld_num<L, SH> (t, e + 3 * cs, stride);
          gm_mul<L, true> (g, Z, Z, t, N, np0);  /* D = Z1 Z2 */
        }
      gm_sub<L, true> (g, X, X, Y, N2);        /* P - B */
      if (!neg)
        {
          gm_sub<L, true> (g, X, X, u, N2);    /* E = P - A - B */
          gm_sub<L, true> (g, Y, Y, u, N2);    /* H = B - A */
          gm_sub<L, true> (g, t, Z, v, N2);    /* F = D - C */
          gm_add<L, true> (g, Z, Z, v);        /* G = D + C */
        }
      else
        {
          gm_add<L, true> (g, X, X, u);
          gm_add<L, true> (g, Y, Y, u);
          gm_add<L, true> (g, t, Z, v);
          gm_sub<L, true> (g, Z, Z, v, N2);
        }
      /* X = E, Y = H, t = F, Z = G */
      if (WANTT3)
        gm_mul<L, true> (g, T, X, Y, N, np0);
      gm_mul<L, true> (g, X, X, t, N, np0);    /* X3 = E F */
      gm_mul<L, true> (g, Y, Z, Y, N, np0);    /* Y3 = G H */
      gm_mul<L, true> (g, Z, t, Z, N, np0);    /* Z3 = F G */
    }
}

/* the precomputed form of an extended point: a = -1 (Y-X, Y+X, k T, 2Z),
   a = 1 (X, Y, k T, Z), k = 2d / d */
template<int L, int A>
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
      gm_sub<L, true> (g, t, Y, X, N2);
      st_num<L> (e, stride, t);
      gm_add<L, true> (g, t, Y, X);
      st_num<L> (e + cs, stride, t);
      gm_mul<L, true> (g, t, T, kd, N, np0);
      st_num<L> (e + 2 * cs, stride, t);
      gm_dbl<L, true> (g, t, Z);
      st_num<L> (e + 3 * cs, stride, t);
    }
  else
    {
      st_num<L> (e, stride, X);
      st_num<L> (e + cs, stride, Y);
      gm_mul<L, true> (g, t, T, kd, N, np0);
      st_num<L> (e + 2 * cs, stride, t);
      st_num<L> (e + 3 * cs, stride, Z);
    }
}

/* Table build, one thread per curve.  pts: x, y, k (Montgomery form,
   curve-interleaved, 3 numbers).  P_j = (2j+1) P for j < nent, by P_(j+1)
   = P_j + 2P (2P in scr, precomputed form).  Extended: tab gets the
   precomputed entries; affine (AFF): tab gets raw X, Y, Z (3 numbers per
   entry) for the host to normalise.  state gets X, Y, Z of P_top. */
template<int L, int A, bool AFF>
__global__ void __launch_bounds__ (GPU_TPB)
edw_build (const uint32_t * __restrict__ pts, uint32_t *tab, uint32_t *scr,
           uint32_t *state, uint32_t nent, uint32_t top, uint32_t nc,
           uint32_t np0, const edw_const<L> kc)
{
  G g;
  g.init (1);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t cs = (size_t) L * nc;
  uint32_t N[L], N2[L], N4[L], X[L], Y[L], Z[L], T[L], kd[L];
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      N[k] = kc.N[k];
      N2[k] = kc.N2[k];
      N4[k] = kc.N4[k];
    }
  ld_num<L> (X, pts + i, nc);
  ld_num<L> (Y, pts + cs + i, nc);
  ld_num<L> (kd, pts + 2 * cs + i, nc);
#pragma unroll
  for (int k = 0; k < L; k++)
    Z[k] = kc.one[k];
  gm_mul<L, true> (g, T, X, Y, N, np0);
  {
    uint32_t X2[L], Y2[L], Z2[L], T2[L];
#pragma unroll
    for (int k = 0; k < L; k++)
      {
        X2[k] = X[k]; Y2[k] = Y[k]; Z2[k] = Z[k];
      }
    edw_dbl<L, A> (g, X2, Y2, Z2, T2, true, N, N2, N4, np0);
    edw_put_entry<L, A> (g, scr + i, nc, X2, Y2, Z2, T2, kd, N, N2, np0);
  }
  const uint32_t ne = AFF ? 3 : 4;
#pragma unroll 1
  for (uint32_t j = 0; j < nent; j++)
    {
      uint32_t *e = tab + (size_t) j * ne * cs + i;
      if (AFF)
        {
          st_num<L> (e, nc, X);
          st_num<L> (e + cs, nc, Y);
          st_num<L> (e + 2 * cs, nc, Z);
        }
      else
        edw_put_entry<L, A> (g, e, nc, X, Y, Z, T, kd, N, N2, np0);
      if (j == top)
        {
          st_num<L> (state + i, nc, X);
          st_num<L> (state + cs + i, nc, Y);
          st_num<L> (state + 2 * cs + i, nc, Z);
        }
      if (j + 1 < nent)
        edw_add<L, A, false, true> (g, X, Y, Z, T, scr + i, nc, false, N, N2,
                                    np0);
    }
}

/* Stage 1: nops ops of the shared digit stream; state X, Y, Z per curve
   (curve-interleaved), tab as made by edw_build (+ host for AFF). */
template<int L, int A, bool AFF>
__global__ void __launch_bounds__ (EDW_TPB, EDW_MINB)
edw_stage1 (const uint32_t * __restrict__ ops, uint32_t nops,
            uint32_t * __restrict__ state, const uint32_t * __restrict__ tab,
            uint32_t nc, uint32_t np0, const edw_const<L> kc)
{
  G g;
  g.init (1);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t cs = (size_t) L * nc;
  const uint32_t ne = AFF ? 3 : 4;
#if EDW_PREFETCH
  extern __shared__ uint32_t edw_smem[];   /* ne L GPU_TPB words */
  uint32_t *sp = edw_smem + threadIdx.x;
  const uint32_t sa = (uint32_t) __cvta_generic_to_shared (sp);
#endif
  uint32_t N[L], N2[L], N4[L], X[L], Y[L], Z[L], T[L];
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      N[k] = kc.N[k];
      N2[k] = kc.N2[k];
      N4[k] = kc.N4[k];
      X[k] = state[k * nc + i];
      Y[k] = state[cs + k * nc + i];
      Z[k] = state[2 * cs + k * nc + i];
      T[k] = 0;
    }
#pragma unroll 1
  for (uint32_t o = 0; o < nops; o++)
    {
      const uint32_t c = ops[o];
      const uint32_t nd = c >> 16;
      const bool add = !(c & OP_NOADD);
      if (EDW_SYNC)
        __syncthreads ();
      const uint32_t *e = tab + (size_t) (c & OP_IDX) * ne * cs
                          + (EDW_TABTEST ? (i & ~31u) : i);
#if EDW_PREFETCH
      if (add)
        {
#pragma unroll
          for (uint32_t q = 0; q < ne * L; q++)
            asm volatile ("cp.async.ca.shared.global [%0], [%1], 4;"
                          :: "r" (sa + q * EDW_TPB * 4), "l" (e + (size_t) q * nc)
                          : "memory");
          asm volatile ("cp.async.commit_group;" ::: "memory");
        }
#endif
#pragma unroll 1
      for (uint32_t j = 0; j < nd; j++)
        edw_dbl<L, A> (g, X, Y, Z, T, add && j + 1 == nd, N, N2, N4, np0);
      if (add)
        {
#if EDW_PREFETCH
          asm volatile ("cp.async.wait_group 0;" ::: "memory");
          edw_add<L, A, AFF, false, true> (g, X, Y, Z, T, sp, EDW_TPB,
                                           (c & OP_NEG) != 0, N, N2, np0);
#else
          edw_add<L, A, AFF, false> (g, X, Y, Z, T, e, nc, (c & OP_NEG) != 0,
                                     N, N2, np0);
#endif
        }
    }
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      state[k * nc + i] = X[k];
      state[cs + k * nc + i] = Y[k];
      state[2 * cs + k * nc + i] = Z[k];
    }
}

/* in-register product / squaring rate (the multiply roofline): 2 per
   iteration, numbers < 2N stay < 2N */
template<int L, bool SQR>
__global__ void __launch_bounds__ (GPU_TPB)
edw_mulrate (uint32_t *d, uint32_t iters, uint32_t nc, uint32_t np0,
             const edw_const<L> kc)
{
  G g;
  g.init (1);
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t N[L], a[L], b[L];
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      N[k] = kc.N[k];
      a[k] = d[k * nc + i];
      b[k] = d[(L + k) * nc + i];
    }
#pragma unroll 1
  for (uint32_t it = 0; it < iters; it++)
    if (SQR)
      {
        gm_sqr<L, true> (g, a, a, N, np0);
        gm_sqr<L, true> (g, b, b, N, np0);
      }
    else
      {
        gm_mul<L, true> (g, a, a, b, N, np0);
        gm_mul<L, true> (g, b, b, a, N, np0);
      }
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      d[k * nc + i] = a[k];
      d[(L + k) * nc + i] = b[k];
    }
}

/* ------------------------------------------------------------------ host */

static mpz_t N, Rm, Rinv;   /* R mod N, R^-1 mod N */

static void to_m (mpz_t r, const mpz_t a) { mpz_mul (r, a, Rm); mpz_mod (r, r, N); }

static void
put_num (std::vector<uint32_t> &v, int c, uint32_t i, uint32_t nc, const mpz_t x)
{
  uint32_t t[L_];
  gpu_to_limbs (t, L_, x);
  for (int k = 0; k < L_; k++)
    v[((size_t) c * L_ + k) * nc + i] = t[k];
}
static void
get_num (mpz_t x, const std::vector<uint32_t> &v, int c, uint32_t i, uint32_t nc)
{
  uint32_t t[L_];
  for (int k = 0; k < L_; k++)
    t[k] = v[((size_t) c * L_ + k) * nc + i];
  gpu_from_limbs (x, t, L_);
}

/* width-w NAF of s; digit at bit position p, digits[p] */
static std::vector<int16_t>
wnaf (const mpz_t s, int w)
{
  size_t nb = mpz_sizeinbase (s, 2);
  size_t nw = (nb + w + 64) / 64 + 1;
  std::vector<uint64_t> k (nw, 0);
  mpz_export (k.data (), NULL, -1, 8, 0, 0, s);
  std::vector<int16_t> d (nb + 1, 0);
  auto bit = [&] (size_t p) { return (int) ((k[p >> 6] >> (p & 63)) & 1); };
  for (size_t p = 0; p <= nb; p++)
    {
      if (!bit (p))
        continue;
      int val = 0;
      for (int j = 0; j < w; j++)
        val |= bit (p + j) << j;
      for (int j = 0; j < w; j++)   /* clear the window */
        k[(p + j) >> 6] &= ~(1ull << ((p + j) & 63));
      if (val >= (1 << (w - 1)))
        {
          d[p] = (int16_t) (val - (1 << w));
          size_t q = p + w;           /* + 2^w at p: carry */
          while (bit (q))
            {
              k[q >> 6] &= ~(1ull << (q & 63));
              q++;
            }
          k[q >> 6] |= 1ull << (q & 63);
        }
      else
        d[p] = (int16_t) val;
    }
  while (d.size () > 1 && d.back () == 0)
    d.pop_back ();
  return d;
}

struct stream {
  std::vector<uint32_t> ops;
  std::vector<uint64_t> dbl_before;   /* doublings before op i */
  uint32_t top;
  uint64_t ndbl, nadd;
};

static stream
make_stream (const std::vector<int16_t> &d)
{
  stream st;
  size_t m = d.size () - 1;
  st.top = (d[m] - 1) / 2;
  st.ndbl = m;
  st.nadd = 0;
  uint32_t nd = 0;
  uint64_t done = 0;
  for (size_t p = m; p-- > 0;)
    {
      nd++;
      if (d[p] != 0)
        {
          int a = abs (d[p]);
          st.dbl_before.push_back (done);
          st.ops.push_back ((nd << 16) | (d[p] < 0 ? OP_NEG : 0) | ((a - 1) / 2));
          done += nd;
          nd = 0;
          st.nadd++;
        }
      if (nd == 65535)
        {
          st.dbl_before.push_back (done);
          st.ops.push_back ((nd << 16) | OP_NOADD);
          done += nd;
          nd = 0;
        }
    }
  if (nd)
    {
      st.dbl_before.push_back (done);
      st.ops.push_back ((nd << 16) | OP_NOADD);
    }
  st.dbl_before.push_back (st.ndbl);
  return st;
}

/* host reference: s P in affine twisted Edwards arithmetic mod N */
static bool
edw_ref (mpz_t rx, mpz_t ry, const mpz_t x, const mpz_t y, const mpz_t d,
         int a, const mpz_t s)
{
  mpz_t qx, qy, t, u, v, w, nx;
  mpz_inits (qx, qy, t, u, v, w, nx, NULL);
  mpz_set (qx, x);
  mpz_set (qy, y);
  bool ok = true;
  auto addp = [&] (const mpz_t x2, const mpz_t y2) {
    /* x3 = (x1y2 + y1x2) / (1 + d x1x2y1y2), y3 = (y1y2 - a x1x2) / (1 - d ...) */
    mpz_mul (t, qx, x2); mpz_mod (t, t, N);          /* x1x2 */
    mpz_mul (u, qy, y2); mpz_mod (u, u, N);          /* y1y2 */
    mpz_mul (v, t, u); mpz_mul (v, v, d); mpz_mod (v, v, N);
    mpz_mul (w, qx, y2); mpz_addmul (w, qy, x2); mpz_mod (w, w, N);
    mpz_add_ui (nx, v, 1);
    if (!mpz_invert (nx, nx, N)) ok = false;
    mpz_mul (nx, nx, w); mpz_mod (nx, nx, N);
    if (a == 1) mpz_sub (u, u, t); else mpz_add (u, u, t);
    mpz_ui_sub (v, 1, v); mpz_mod (v, v, N);
    if (!mpz_invert (v, v, N)) ok = false;
    mpz_mul (qy, u, v); mpz_mod (qy, qy, N);
    mpz_set (qx, nx);
  };
  for (long b = (long) mpz_sizeinbase (s, 2) - 2; b >= 0; b--)
    {
      mpz_set (rx, qx); mpz_set (ry, qy);
      addp (rx, ry);
      if (mpz_tstbit (s, b))
        addp (x, y);
    }
  mpz_set (rx, qx);
  mpz_set (ry, qy);
  mpz_clears (qx, qy, t, u, v, w, nx, NULL);
  return ok;
}

static double
median3 (std::vector<double> v)
{
  std::sort (v.begin (), v.end ());
  return v[v.size () / 2];
}

typedef void (*stage1_fn) (const uint32_t *, uint32_t, uint32_t *,
                           const uint32_t *, uint32_t, uint32_t,
                           const edw_const<L_>);
typedef void (*build_fn) (const uint32_t *, uint32_t *, uint32_t *,
                          uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t,
                          const edw_const<L_>);

static void
kinfo (const char *name, const void *fn, size_t sm = 0, int tpb = GPU_TPB)
{
  cudaFuncAttributes fa;
  if (sm > 48 * 1024)
    CK (cudaFuncSetAttribute (fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              (int) sm));
  CK (cudaFuncGetAttributes (&fa, fn));
  int b = 0;
  CK (cudaOccupancyMaxActiveBlocksPerMultiprocessor (&b, fn, tpb, sm));
  printf ("KERNEL L=%d %-22s regs %3d  local %4zu B  smem %6zu B  blocks/SM %d"
          " x %d threads\n", L_, name, fa.numRegs, fa.localSizeBytes, sm, b, tpb);
}
/* dynamic shared memory of edw_stage1 (the prefetched entry) */
static size_t
edw_smem_bytes (int aff)
{
  return EDW_PREFETCH ? (size_t) (aff ? 3 : 4) * L_ * EDW_TPB * 4 : 0;
}

int
main (int argc, char **argv)
{
  if (argc < 4)
    {
      fprintf (stderr, "usage: %s check|bench B1 w,w,.. [target_ms]\n", argv[0]);
      return 1;
    }
  const bool check = strcmp (argv[1], "check") == 0;
  const unsigned long B1 = strtoul (argv[2], NULL, 10);
  std::vector<int> ws;
  for (char *p = argv[3]; *p;)
    {
      ws.push_back (strtol (p, &p, 10));
      if (*p == ',') p++;
    }
  const double target_ms = argc > 4 ? atof (argv[4]) : 400.0;
  const int L = L_;

  auto p2fn = gpu_stage1_kernel<L_, true, 12>;
  auto p3fn = gpu_stage1_kernel<L_, true, 3>;
  stage1_fn efn[2][2] = {
    { edw_stage1<L_, -1, false>, edw_stage1<L_, -1, true> },
    { edw_stage1<L_, 1, false>, edw_stage1<L_, 1, true> } };
  build_fn bfn[2][2] = {
    { edw_build<L_, -1, false>, edw_build<L_, -1, true> },
    { edw_build<L_, 1, false>, edw_build<L_, 1, true> } };
  const char *ename[2][2] = { { "edw a=-1 ext", "edw a=-1 aff" },
                              { "edw a=+1 ext", "edw a=+1 aff" } };
  kinfo ("param2 ladder", (const void *) p2fn);
  kinfo ("param3 ladder", (const void *) p3fn);
  for (int ai = 0; ai < 2; ai++)
    for (int f = 0; f < 2; f++)
      kinfo (ename[ai][f], (const void *) efn[ai][f], edw_smem_bytes (f),
             EDW_TPB);
  kinfo ("edw build a=-1", (const void *) bfn[0][0]);
  kinfo ("mulrate mul", (const void *) edw_mulrate<L_, false>);
  kinfo ("mulrate sqr", (const void *) edw_mulrate<L_, true>);

  int blocks = 0, sms = 0;
  CK (cudaOccupancyMaxActiveBlocksPerMultiprocessor (&blocks, (const void *) p2fn,
                                                     GPU_TPB, 0));
  CK (cudaDeviceGetAttribute (&sms, cudaDevAttrMultiProcessorCount, 0));
  uint32_t nc = getenv ("CURVES") ? atoi (getenv ("CURVES"))
                                  : blocks * sms * GPU_TPB;
  nc = (nc + 255) / 256 * 256;   /* whole blocks of 128 and of 256 */
  const uint32_t gblocks = nc / GPU_TPB;
  printf ("L=%d curves %u (param-2 kernel: %d blocks/SM x %d SMs x %d); "
          "EDW_PREFETCH %d EDW_MINB %d EDW_TABTEST %d EDW_TPB %d EDW_SYNC %d\n",
          L, nc, blocks, sms, GPU_TPB, EDW_PREFETCH, EDW_MINB, EDW_TABTEST,
          EDW_TPB, EDW_SYNC);

  gmp_randstate_t rs;
  gmp_randinit_default (rs);
  gmp_randseed_ui (rs, 20261130 + L);
  mpz_inits (N, Rm, Rinv, NULL);
  mpz_t x, y, d, t, u, s;
  mpz_inits (x, y, d, t, u, s, NULL);
  mpz_urandomb (N, rs, 32 * L - GPU_SPARE_BITS);
  mpz_setbit (N, 32 * L - GPU_SPARE_BITS - 1);
  mpz_nextprime (N, N);   /* prime: the reference's inversions never fail */
  if (mpz_sizeinbase (N, 2) > 32 * L - GPU_SPARE_BITS)
    return 1;
  mpz_set_ui (Rm, 0);
  mpz_setbit (Rm, 32 * L);
  mpz_invert (Rinv, Rm, N);
  mpz_mod (Rm, Rm, N);
  const uint32_t np0 = gpu_find_np0 (N);
  edw_const<L_> kc;
  gpu_to_limbs (kc.N, L, N);
  mpz_mul_2exp (t, N, 1); gpu_to_limbs (kc.N2, L, t);
  mpz_mul_2exp (t, N, 2); gpu_to_limbs (kc.N4, L, t);
  gpu_to_limbs (kc.one, L, Rm);
  gpu_s1_const pc = {};
  gpu_to_limbs (pc.N, L, N);
  mpz_mul_2exp (t, N, 1); gpu_to_limbs (pc.N2, L, t);
  pc.param = 2;

  __ecm_compute_s (s, B1, NULL);
  const uint64_t s_nbits = mpz_sizeinbase (s, 2);
  printf ("B1=%lu: s has %lu bits\n", B1, (unsigned long) s_nbits);

  /* curves: a = -1 and a = 1, random x, y, d = (a x^2 + y^2 - 1) / (x^2 y^2) */
  std::vector<uint32_t> pts[2];
  const int nref = 6;
  uint32_t refi[nref] = { 0, 1, 2, nc / 3, nc / 2 + 7, nc - 1 };
  mpz_t refx[2][nref], refy[2][nref], refd[2][nref];
  for (int ai = 0; ai < 2; ai++)
    {
      int a = ai == 0 ? -1 : 1;
      pts[ai].assign ((size_t) 3 * L * nc, 0);
      for (int r = 0; r < nref; r++)
        mpz_inits (refx[ai][r], refy[ai][r], refd[ai][r], NULL);
      for (uint32_t i = 0; i < nc; i++)
        {
          do
            {
              mpz_urandomm (x, rs, N);
              mpz_urandomm (y, rs, N);
              mpz_mul (t, x, x); mpz_mul (u, y, y);
              mpz_mul (d, t, u); mpz_mod (d, d, N);
              if (a == 1) mpz_add (u, u, t); else mpz_sub (u, u, t);
              mpz_sub_ui (u, u, 1);
            }
          while (!mpz_invert (d, d, N));
          mpz_mul (d, d, u); mpz_mod (d, d, N);
          for (int r = 0; r < nref; r++)
            if (refi[r] == i)
              {
                mpz_set (refx[ai][r], x); mpz_set (refy[ai][r], y);
                mpz_set (refd[ai][r], d);
              }
          to_m (t, x); put_num (pts[ai], 0, i, nc, t);
          to_m (t, y); put_num (pts[ai], 1, i, nc, t);
          if (a == -1) mpz_mul_2exp (d, d, 1);
          to_m (t, d); put_num (pts[ai], 2, i, nc, t);
        }
    }

  /* host references for the check */
  mpz_t rx[2][nref], ry[2][nref];
  if (check)
    {
#pragma omp parallel for collapse (2)
      for (int ai = 0; ai < 2; ai++)
        for (int r = 0; r < nref; r++)
          {
            mpz_inits (rx[ai][r], ry[ai][r], NULL);
            if (!edw_ref (rx[ai][r], ry[ai][r], refx[ai][r], refy[ai][r],
                          refd[ai][r], ai == 0 ? -1 : 1, s))
              printf ("reference curve %d a %d hit a non-invertible\n", r, ai);
          }
    }

  /* device buffers */
  int wmax = *std::max_element (ws.begin (), ws.end ());
  size_t tabw = (size_t) (1u << (wmax - 2)) * 4 * L * nc;
  uint32_t *gpts, *gtab, *gscr, *gstate, *gops, *gs, *gdata, *gdd, *gN;
  CK (cudaMalloc (&gpts, (size_t) 3 * L * nc * 4));
  if (cudaMalloc (&gtab, tabw * 4) != cudaSuccess)
    {
      fprintf (stderr, "table of w=%d (%.2f GB) does not fit\n", wmax, tabw * 4e-9);
      return 1;
    }
  CK (cudaMalloc (&gscr, (size_t) 4 * L * nc * 4));
  CK (cudaMalloc (&gstate, (size_t) 3 * L * nc * 4));
  CK (cudaMalloc (&gdata, (size_t) 4 * L * nc * 4));
  CK (cudaMalloc (&gdd, (size_t) L * nc * 4));
  CK (cudaMalloc (&gN, L * 4));
  CK (cudaMemcpy (gN, kc.N, L * 4, cudaMemcpyHostToDevice));
  std::vector<uint32_t> sw ((s_nbits + 31) / 32, 0);
  mpz_export (sw.data (), NULL, -1, 4, 0, 0, s);
  CK (cudaMalloc (&gs, sw.size () * 4));
  CK (cudaMemcpy (gs, sw.data (), sw.size () * 4, cudaMemcpyHostToDevice));
  {
    /* ladder data: random < N; d for -param 2 per curve */
    std::vector<uint32_t> data ((size_t) 4 * L * nc), dd ((size_t) L * nc);
    for (size_t i = 0; i < (size_t) nc; i++)
      {
        for (int k = 0; k < 4; k++)
          {
            mpz_urandomm (t, rs, N);
            gpu_to_limbs (&data[(i * 4 + k) * L], L, t);
          }
        mpz_urandomm (t, rs, N);
        gpu_to_limbs (&dd[i * L], L, t);
      }
    CK (cudaMemcpy (gdata, data.data (), data.size () * 4, cudaMemcpyHostToDevice));
    CK (cudaMemcpy (gdd, dd.data (), dd.size () * 4, cudaMemcpyHostToDevice));
  }
  cudaEvent_t e0, e1;
  CK (cudaEventCreate (&e0));
  CK (cudaEventCreate (&e1));
  auto elapsed = [&] () {
    float ms;
    CK (cudaEventSynchronize (e1));
    CK (cudaEventElapsedTime (&ms, e0, e1));
    return (double) ms;
  };

  /* bits per launch (fixed, like the stage-1 pacing at steady state) */
  const uint64_t chunk = 1024;
  auto time_ladder = [&] (int P, uint64_t nbits) {
    CK (cudaEventRecord (e0));
    for (uint64_t b = 1; b < 1 + nbits; b += chunk)
      {
        uint64_t c = std::min<uint64_t> (chunk, 1 + nbits - b);
        if (P == 2)
          p2fn<<<gblocks, GPU_TPB>>> (gs, s_nbits, b, c, gdata, gN, np0, 0, 1,
                                      gdd, NULL, pc);
        else
          p3fn<<<gblocks, GPU_TPB>>> (gs, s_nbits, b, c, gdata, gN, np0,
                                      0x9e3779b9u, 1, NULL, NULL, pc);
      }
    CK (cudaEventRecord (e1));
    CK (cudaGetLastError ());
    return elapsed () * 1e6 / ((double) nbits * nc);   /* ns per curve-bit */
  };
  /* ops [o0, o1) of a stream on the device, launches of ~chunk doublings */
  auto run_ops = [&] (stage1_fn fn, int aff, const stream &st, size_t o0,
                      size_t o1) {
    CK (cudaEventRecord (e0));
    size_t o = o0;
    while (o < o1)
      {
        size_t e = o + 1;
        while (e < o1 && st.dbl_before[e] - st.dbl_before[o] < chunk)
          e++;
        fn<<<nc / EDW_TPB, EDW_TPB, edw_smem_bytes (aff)>>> (gops + o, (uint32_t) (e - o),
                                                  gstate, gtab, nc, np0, kc);
        o = e;
      }
    CK (cudaEventRecord (e1));
    CK (cudaGetLastError ());
    return elapsed ();
  };
  auto upload_ops = [&] (const stream &st) {
    if (gops) CK (cudaFree (gops));
    CK (cudaMalloc (&gops, st.ops.size () * 4));
    CK (cudaMemcpy (gops, st.ops.data (), st.ops.size () * 4,
                    cudaMemcpyHostToDevice));
  };
  gops = NULL;

  /* build a table (and the starting point) for (ai, aff, w, top) */
  double inv_host_s = 0;
  auto build = [&] (int ai, int aff, int w, uint32_t top) {
    uint32_t nent = 1u << (w - 2);
    CK (cudaMemcpy (gpts, pts[ai].data (), pts[ai].size () * 4,
                    cudaMemcpyHostToDevice));
    CK (cudaEventRecord (e0));
    bfn[ai][aff]<<<gblocks, GPU_TPB>>> (gpts, gtab, gscr, gstate, nent, top, nc,
                                        np0, kc);
    CK (cudaEventRecord (e1));
    CK (cudaGetLastError ());
    double ms = elapsed ();
    if (aff)
      {
        /* host: batched inversion per curve, then (y-x, y+x, 2dxy) or
           (x, y, dxy), Montgomery form, < N */
        double h0 = omp_get_wtime ();
        size_t cs = (size_t) L * nc;
        std::vector<uint32_t> raw ((size_t) nent * 3 * cs);
        CK (cudaMemcpy (raw.data (), gtab, raw.size () * 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> out ((size_t) nent * 3 * cs);
#pragma omp parallel
        {
          mpz_t X, Y, Z, k, acc, iv, q;
          mpz_inits (X, Y, Z, k, acc, iv, q, NULL);
          std::vector<__mpz_struct> pre (nent);
          for (auto &p : pre) mpz_init (&p);
          uint32_t tl[L_];
#pragma omp for schedule (static)
          for (uint32_t i = 0; i < nc; i++)
            {
              auto get = [&] (mpz_t r, size_t base) {
                for (int kk = 0; kk < L_; kk++)
                  tl[kk] = raw[base + (size_t) kk * nc + i];
                gpu_from_limbs (r, tl, L_);
              };
              auto put = [&] (size_t base, mpz_t v) {
                gpu_to_limbs (tl, L_, v);
                for (int kk = 0; kk < L_; kk++)
                  out[base + (size_t) kk * nc + i] = tl[kk];
              };
              mpz_set_ui (acc, 1);
              for (uint32_t j = 0; j < nent; j++)
                {
                  get (Z, ((size_t) j * 3 + 2) * cs);
                  mpz_set (&pre[j], acc);
                  mpz_mul (acc, acc, Z); mpz_mod (acc, acc, N);
                }
              if (!mpz_invert (iv, acc, N))
                fprintf (stderr, "batched inversion: curve %u not invertible\n", i);
              for (uint32_t j = nent; j-- > 0;)
                {
                  get (Z, ((size_t) j * 3 + 2) * cs);
                  mpz_mul (q, iv, &pre[j]); mpz_mod (q, q, N);   /* 1/Z_j */
                  mpz_mul (iv, iv, Z); mpz_mod (iv, iv, N);
                  get (X, ((size_t) j * 3) * cs);
                  get (Y, ((size_t) j * 3 + 1) * cs);
                  mpz_mul (X, X, q); mpz_mod (X, X, N);        /* x (plain) */
                  mpz_mul (Y, Y, q); mpz_mod (Y, Y, N);
                  for (int kk = 0; kk < L_; kk++)
                    tl[kk] = pts[ai][((size_t) 2 * L_ + kk) * nc + i];
                  gpu_from_limbs (k, tl, L_);                   /* k R */
                  mpz_mul (Z, X, Y); mpz_mul (Z, Z, k); mpz_mod (Z, Z, N); /* k x y R */
                  if (ai == 0)
                    {
                      mpz_sub (q, Y, X); mpz_mul (q, q, Rm); mpz_mod (q, q, N);
                      mpz_add (Y, Y, X); mpz_mul (Y, Y, Rm); mpz_mod (Y, Y, N);
                      put (((size_t) j * 3) * cs, q);
                      put (((size_t) j * 3 + 1) * cs, Y);
                    }
                  else
                    {
                      mpz_mul (X, X, Rm); mpz_mod (X, X, N);
                      mpz_mul (Y, Y, Rm); mpz_mod (Y, Y, N);
                      put (((size_t) j * 3) * cs, X);
                      put (((size_t) j * 3 + 1) * cs, Y);
                    }
                  put (((size_t) j * 3 + 2) * cs, Z);
                }
            }
          for (auto &p : pre) mpz_clear (&p);
          mpz_clears (X, Y, Z, k, acc, iv, q, NULL);
        }
        CK (cudaMemcpy (gtab, out.data (), out.size () * 4, cudaMemcpyHostToDevice));
        inv_host_s = omp_get_wtime () - h0;
      }
    return ms;
  };

  /* in-register product / squaring rates */
  double ns_mul = 0, ns_sqr = 0;
  {
    std::vector<uint32_t> v ((size_t) 2 * L * nc);
    for (uint32_t i = 0; i < nc; i++)
      for (int c = 0; c < 2; c++)
        {
          mpz_urandomm (t, rs, N);
          put_num (v, c, i, nc, t);
        }
    CK (cudaMemcpy (gdata, v.data (), v.size () * 4, cudaMemcpyHostToDevice));
    for (int sq = 0; sq < 2; sq++)
      {
        uint32_t iters = 64;
        std::vector<double> r;
        for (int rep = 0; rep < 4; rep++)
          {
            CK (cudaEventRecord (e0));
            if (sq) edw_mulrate<L_, true><<<gblocks, GPU_TPB>>> (gdata, iters, nc, np0, kc);
            else edw_mulrate<L_, false><<<gblocks, GPU_TPB>>> (gdata, iters, nc, np0, kc);
            CK (cudaEventRecord (e1));
            double ms = elapsed ();
            if (rep == 0)
              {
                iters = (uint32_t) std::max (64.0, iters * 200.0 / ms);
                continue;
              }
            r.push_back (ms * 1e6 / (2.0 * iters * nc));
          }
        (sq ? ns_sqr : ns_mul) = median3 (r);
      }
    printf ("RATE L=%d ns per product %.4f, per squaring %.4f (S/M %.3f; "
            "in registers, GPU-wide, %u curves)\n", L, ns_mul, ns_sqr,
            ns_sqr / ns_mul, nc);
    /* fresh ladder data again (the rate kernel used the first 2 numbers) */
  }

  double sm = 0;   /* stage-1 per-bit time for the ladder, for TBITS */
  uint64_t tbits = 0;
  if (!check)
    {
      double ns = time_ladder (2, 256);
      ns = time_ladder (2, 512);
      tbits = getenv ("TBITS") ? atoll (getenv ("TBITS"))
              : (uint64_t) (target_ms * 1e6 / (ns * nc));
      tbits = std::max<uint64_t> (2048, std::min<uint64_t> (tbits, s_nbits - 2));
      printf ("timing %lu bits per run (~%.0f ms for the -param 2 ladder)\n",
              (unsigned long) tbits, ns * nc * tbits * 1e-6);
      sm = ns;
    }

  std::vector<double> p2_all, p3_all;
  auto ladders = [&] (int reps) {
    std::vector<double> a, b;
    for (int r = 0; r < reps; r++)
      {
        a.push_back (time_ladder (2, tbits));
        b.push_back (time_ladder (3, tbits));
      }
    p2_all.insert (p2_all.end (), a.begin (), a.end ());
    p3_all.insert (p3_all.end (), b.begin (), b.end ());
    printf ("LADDER L=%d p2 %.4f p3 %.4f ns/curve-bit (medians of %d)\n", L,
            median3 (a), median3 (b), reps);
    return std::make_pair (median3 (a), median3 (b));
  };
  if (!check)
    ladders (3);

  int fails = 0;
  bool did_rates[2][2] = {};
  for (int w : ws)
    {
      std::vector<int16_t> dg = wnaf (s, w);
      {
        /* the recoding is exact: sum d_p 2^p == s */
        mpz_set_ui (t, 0);
        for (size_t p = dg.size (); p-- > 0;)
          {
            mpz_mul_2exp (t, t, 1);
            if (dg[p] > 0) mpz_add_ui (t, t, dg[p]);
            else if (dg[p] < 0) mpz_sub_ui (t, t, -dg[p]);
          }
        if (mpz_cmp (t, s) != 0)
          {
            printf ("wNAF w=%d WRONG\n", w);
            return 1;
          }
      }
      stream st = make_stream (dg);
      upload_ops (st);
      printf ("w=%d: %lu doublings, %lu additions (1 per %.3f bits), %zu ops, "
              "table %u points\n", w, (unsigned long) st.ndbl,
              (unsigned long) st.nadd, (double) st.ndbl / st.nadd,
              st.ops.size (), 1u << (w - 2));
      for (int ai = 0; ai < 2; ai++)
        for (int aff = 0; aff < 2; aff++)
          {
            double bms = build (ai, aff, w, st.top);
            double bns = bms * 1e6 / nc;
            size_t tbytes = (size_t) (1u << (w - 2)) * (aff ? 3 : 4) * L * 4;
            if (check)
              {
                run_ops (efn[ai][aff], aff, st, 0, st.ops.size ());
                std::vector<uint32_t> o ((size_t) 3 * L * nc);
                CK (cudaMemcpy (o.data (), gstate, o.size () * 4,
                                cudaMemcpyDeviceToHost));
                int bad = 0;
                for (int r = 0; r < nref; r++)
                  {
                    mpz_t X, Y, Z;
                    mpz_inits (X, Y, Z, NULL);
                    get_num (X, o, 0, refi[r], nc);
                    get_num (Y, o, 1, refi[r], nc);
                    get_num (Z, o, 2, refi[r], nc);
                    int ok = mpz_invert (Z, Z, N);
                    mpz_mul (X, X, Z); mpz_mod (X, X, N);
                    mpz_mul (Y, Y, Z); mpz_mod (Y, Y, N);
                    if (!ok || mpz_cmp (X, rx[ai][r]) || mpz_cmp (Y, ry[ai][r]))
                      bad++;
                    mpz_clears (X, Y, Z, NULL);
                  }
                fails += bad;
                printf ("CHECK L=%d %s w=%d: %d/%d curves equal to GMP\n", L,
                        ename[ai][aff], w, nref - bad, nref);
                continue;
              }
            /* timing: a prefix of the real stream with >= tbits doublings */
            size_t o1 = 0;
            while (o1 < st.ops.size () && st.dbl_before[o1] < tbits)
              o1++;
            uint64_t nd = st.dbl_before[o1];
            uint64_t na = 0;
            for (size_t o = 0; o < o1; o++)
              na += !(st.ops[o] & OP_NOADD);
            if (!did_rates[ai][aff])
              {
                /* doubling-only and "doubling with T + addition" rates */
                did_rates[ai][aff] = true;
                stream sd, s1;
                for (uint64_t b = 0; b < tbits; b += 1024)
                  {
                    sd.dbl_before.push_back (b);
                    sd.ops.push_back ((1024u << 16) | OP_NOADD);
                  }
                sd.dbl_before.push_back (sd.ops.size () * 1024);
                uint32_t nent = 1u << (w - 2), rr = 12345;
                uint64_t n1 = tbits / 2;
                for (uint64_t b = 0; b < n1; b++)
                  {
                    rr = rr * 1103515245u + 12345u;
                    s1.dbl_before.push_back (b);
                    s1.ops.push_back ((1u << 16) | ((rr >> 16) % nent)
                                      | ((rr >> 8) & 1 ? OP_NEG : 0));
                  }
                s1.dbl_before.push_back (n1);
                /* additions only (no doublings between them; T stale, so
                   the values are meaningless): the addition's code alone */
                stream sa = s1;
                for (auto &op : sa.ops)
                  op &= 0xffffu;
                for (size_t q = 0; q < sa.dbl_before.size (); q++)
                  sa.dbl_before[q] = q * 8;   /* 128 additions per launch */
                std::vector<double> td, t1, ta;
                for (int rep = 0; rep < 3; rep++)
                  {
                    upload_ops (sd);
                    td.push_back (run_ops (efn[ai][aff], aff, sd, 0, sd.ops.size ())
                                  * 1e6 / ((double) sd.ops.size () * 1024 * nc));
                    upload_ops (s1);
                    t1.push_back (run_ops (efn[ai][aff], aff, s1, 0, s1.ops.size ())
                                  * 1e6 / ((double) n1 * nc));
                    upload_ops (sa);
                    ta.push_back (run_ops (efn[ai][aff], aff, sa, 0, sa.ops.size ())
                                  * 1e6 / ((double) n1 * nc));
                  }
                upload_ops (st);
                double dbl = median3 (td), op1 = median3 (t1), ao = median3 (ta);
                printf ("OPRATE L=%d %s: doubling %.4f ns, doubling+T+addition "
                        "%.4f ns -> addition (incl. T) %.4f ns per curve; "
                        "products/s: doubling %.4g, addition %.4g\n",
                        L, ename[ai][aff], dbl, op1, op1 - dbl,
                        7.0 / (dbl * 1e-9),
                        ((ai == 0 ? 8.0 : 9.0) - aff) / ((op1 - dbl) * 1e-9));
                /* the products of the doubling (3M+4S) and of the
                   addition (+T: 8M / 7M a=-1, 9M / 8M a=1) at the
                   in-register rates */
                double rd = 3 * ns_mul + 4 * ns_sqr;
                double ra = ((ai == 0 ? 8 : 9) - aff) * ns_mul;
                printf ("ROOF L=%d %s: doubling at %.1f %% of the in-register "
                        "product rate, addition %.1f %%; additions alone %.4f ns"
                        " (%.1f %% of the rate of their %dM)\n", L, ename[ai][aff],
                        100 * rd / dbl, 100 * ra / (op1 - dbl), ao,
                        100 * (ra - ns_mul) / ao, (ai == 0 ? 7 : 8) - aff);
              }
            std::vector<double> te, tp;
            for (int rep = 0; rep < 3; rep++)
              {
                tp.push_back (time_ladder (2, tbits));
                te.push_back (run_ops (efn[ai][aff], aff, st, 0, o1) * 1e6
                              / ((double) nd * nc));
              }
            p2_all.insert (p2_all.end (), tp.begin (), tp.end ());
            double ne = median3 (te), np2 = median3 (tp);
            printf ("RES L=%d a=%+d %s w=%d ns/bit %.4f p2adj %.4f ratio %.4f "
                    "adds/bit %.5f build_ns_per_curve %.1f table_B_per_curve %zu"
                    " host_norm_s %.2f\n", L, ai == 0 ? -1 : 1,
                    aff ? "aff" : "ext", w, ne, np2, ne / np2,
                    (double) na / nd, bns, tbytes, aff ? inv_host_s : 0.0);
            fflush (stdout);
          }
    }
  if (!check)
    {
      auto lp = ladders (3);
      printf ("LADDER_ALL L=%d p2 median of %zu: %.4f; p3 median of %zu: %.4f;"
              " p3/p2 %.4f\n", L, p2_all.size (), median3 (p2_all),
              p3_all.size (), median3 (p3_all),
              median3 (p3_all) / median3 (p2_all));
      (void) lp;
    }
  if (check)
    printf ("CHECK L=%d %s\n", L, fails ? "FAIL" : "ALL OK");
  (void) sm;
  return fails != 0;
}
