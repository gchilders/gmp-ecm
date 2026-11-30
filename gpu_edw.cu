/* gpu_edw.cu: GPU stage 1 on twisted Edwards curves (host side; API and
   scalar format in gpu_edw.h, kernels in gpu_edw_kernel.cuh).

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

/* One call = one or more sub-batches (as many curves as fit in device
 * memory with their tables), each:
 *   1. edw_build_kernel: per curve the odd multiples P .. (2^(w-1)-1) P
 *      (P_(j+1) = P_j + 2P, extended coordinates), stored as
 *      (X_j Q_(j-1), Y_j Q_(j-1), Z_j) with Q_j = Z_0 .. Z_j, and Q_last;
 *   2. a product tree of the Q_last over all curves (edw_tree_kernel, all
 *      curves have the same N), one inversion on the host, the tree back
 *      down: 1 / Q_last per curve.  If the product is not invertible, the
 *      curves whose Q_last has a gcd > 1 with N get that gcd as their
 *      result and drop out of the tree (their Q_last := 1), and the tree is
 *      made again: the other curves are unaffected;
 *   3. edw_norm_kernel: affine entries (y - x, y + x, 2d x y) < N;
 *   4. edw_stage1_kernel over the op stream, ~100 ms launches (gpu_pace),
 *      the state staying on the GPU between launches.
 * Shapes: solo (one thread per curve, L <= GPU_SOLO_MAX_L) and distributed
 * (TPI = 2..32 lanes, L <= GPU_DIST_MAX_L), timed against each other like
 * the stage-1 planner (gpu_ecm_stage1_plan) does. */

#ifndef __CUDACC__
#error "This file should only be compiled with nvcc"
#endif

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

#include <gmp.h>
#include <cuda.h>

#include "gpu_edw.h"
#include "cudacommon.h"
#include "gpu_common.cuh"
#include "gpu_kernels.h"

#include "ecm.h"
#include "ecm-gpu.h"

/* ------------------------------------------------------------ recoding */

extern "C"
uint32_t *
gpu_edw_recode (const mpz_t s, int w, size_t *nops, uint64_t *ndbl,
                uint64_t *nadd)
{
  if (mpz_sgn (s) <= 0 || w < GPU_EDW_MIN_W || w > GPU_EDW_MAX_W)
    return NULL;
  /* width-w NAF, digit at bit p, least significant first */
  const size_t nb = mpz_sizeinbase (s, 2);
  std::vector<uint64_t> k ((nb + w + 64) / 64 + 1, 0);
  mpz_export (k.data (), NULL, -1, 8, 0, 0, s);
  auto bit = [&] (size_t p) { return (int) ((k[p >> 6] >> (p & 63)) & 1); };
  std::vector<std::pair<size_t, int> > dg;   /* (position, digit) */
  for (size_t p = 0; p <= nb; p++)
    {
      if (!bit (p))
        continue;
      int val = 0;
      for (int j = 0; j < w; j++)
        val |= bit (p + j) << j;
      for (int j = 0; j < w; j++)
        k[(p + j) >> 6] &= ~(1ull << ((p + j) & 63));
      if (val >= (1 << (w - 1)))
        {
          dg.push_back (std::make_pair (p, val - (1 << w)));
          size_t q = p + w;                /* + 2^w at p: carry */
          while (bit (q))
            {
              k[q >> 6] &= ~(1ull << (q & 63));
              q++;
            }
          k[q >> 6] |= 1ull << (q & 63);
        }
      else
        dg.push_back (std::make_pair (p, val));
    }
  /* most significant first: ops */
  std::vector<uint32_t> ops;
  uint64_t nd_all = 0, na = 0;
  size_t pos = dg.back ().first;
  assert (dg.back ().second > 0);
  ops.push_back ((uint32_t) (dg.back ().second - 1) / 2);
  for (size_t q = dg.size () - 1; q-- > 0;)
    {
      uint64_t gap = pos - dg[q].first;
      pos = dg[q].first;
      while (gap > 65535)
        {
          ops.push_back ((65535u << GPU_EDW_OP_SHIFT) | GPU_EDW_OP_NOADD);
          gap -= 65535;
          nd_all += 65535;
        }
      int e = dg[q].second;
      ops.push_back (((uint32_t) gap << GPU_EDW_OP_SHIFT)
                     | (e < 0 ? GPU_EDW_OP_NEG : 0) | (uint32_t) ((abs (e) - 1) / 2));
      nd_all += gap;
      na++;
    }
  /* trailing doublings (the 2-part of s) */
  uint64_t gap = pos;
  while (gap > 0)
    {
      uint32_t c = gap > 65535 ? 65535 : (uint32_t) gap;
      ops.push_back ((c << GPU_EDW_OP_SHIFT) | GPU_EDW_OP_NOADD);
      gap -= c;
      nd_all += c;
    }
  uint32_t *r = (uint32_t *) malloc (ops.size () * sizeof (uint32_t));
  if (r == NULL)
    return NULL;
  memcpy (r, ops.data (), ops.size () * sizeof (uint32_t));
  *nops = ops.size ();
  if (ndbl != NULL)
    *ndbl = nd_all;
  if (nadd != NULL)
    *nadd = na;
  return r;
}

/* ------------------------------------------------------------- planner */

struct edw_plan_t {
  uint32_t n_min;        /* key: minimal limb count */
  uint32_t req_curves;   /* key: requested curves (0 = fill the GPU) */
  uint32_t ftpi, fL;     /* key: the shape GMPECM_EDW_KERNEL forces */
  uint32_t tpi, L;
  uint32_t curves;       /* fill count of the shape (or req_curves) */
  const gpu_edw_fns *k;
};

static std::vector<edw_plan_t> edw_plans;

static uint32_t
round_up (uint32_t a, uint32_t m)
{
  return (a + m - 1) / m * m;
}

static uint32_t
n_min_of (size_t bits)
{
  return (uint32_t) ((bits + GPU_SPARE_BITS + 31) / 32);
}

static const gpu_edw_fns *
edw_kernels (uint32_t tpi, uint32_t L)
{
  const gpu_kernel_set *ks = gpu_kernels (tpi, L);
  if (ks == NULL || tpi > 32)
    return NULL;
  return ks->edw.s1 != NULL ? &ks->edw : NULL;
}

extern "C"
size_t
gpu_edw_max_bits (void)
{
  size_t best = 0;
  for (uint32_t tpi = 1; tpi <= 32; tpi *= 2)
    {
      uint32_t maxL = tpi == 1 ? GPU_SOLO_MAX_L : GPU_DIST_MAX_L;
      for (uint32_t L = 1; L <= maxL; L++)
        if (edw_kernels (tpi, L) != NULL)
          best = std::max (best, (size_t) 32 * tpi * L - GPU_SPARE_BITS);
    }
  return best;
}

static uint32_t
edw_fill (const gpu_edw_fns *k, uint32_t tpi)
{
  int device, sms, blocks = 0;
  CUDA_CHECK (cudaGetDevice (&device));
  CUDA_CHECK (cudaDeviceGetAttribute (&sms, cudaDevAttrMultiProcessorCount,
                                      device));
  CUDA_CHECK (cudaOccupancyMaxActiveBlocksPerMultiprocessor (
                  &blocks, (const void *) k->s1, GPU_TPB, 0));
  if (blocks < 1)
    blocks = 1;
  return (uint32_t) blocks * sms * (GPU_TPB / tpi);
}

/* seconds per curve-bit of plan P: a stream of "12 doublings + 1 addition"
   on zeroed data and a 16-entry table (the kernels have no data-dependent
   branches) */
static double
edw_time_plan (const edw_plan_t &p)
{
  const uint32_t padded = round_up (p.curves, GPU_TPB / p.tpi);
  const uint32_t nthr = padded * p.tpi;
  const uint32_t nent = 16;
  const size_t cs = (size_t) p.L * nthr;
  std::vector<uint32_t> ops (4096);
  uint32_t rr = 12345;
  for (size_t i = 0; i < ops.size (); i++)
    {
      rr = rr * 1103515245u + 12345u;
      ops[i] = (12u << GPU_EDW_OP_SHIFT) | ((rr >> 16) % nent)
               | ((rr >> 8) & 1 ? GPU_EDW_OP_NEG : 0);
    }
  uint32_t *gops, *gstate, *gtab, *gN;
  CUDA_CHECK (cudaMalloc ((void **) &gops, ops.size () * 4));
  CUDA_CHECK (cudaMemcpy (gops, ops.data (), ops.size () * 4,
                          cudaMemcpyHostToDevice));
  CUDA_CHECK (cudaMalloc ((void **) &gstate, 3 * cs * 4));
  CUDA_CHECK (cudaMemset (gstate, 0, 3 * cs * 4));
  CUDA_CHECK (cudaMalloc ((void **) &gtab, (size_t) nent * 3 * cs * 4));
  CUDA_CHECK (cudaMemset (gtab, 0, (size_t) nent * 3 * cs * 4));
  CUDA_CHECK (cudaMalloc ((void **) &gN, (size_t) p.tpi * p.L * 4));
  CUDA_CHECK (cudaMemset (gN, 0, (size_t) p.tpi * p.L * 4));
  gpu_edw_const kc;
  memset (&kc, 0, sizeof (kc));
  cudaEvent_t e0, e1;
  CUDA_CHECK (cudaEventCreate (&e0));
  CUDA_CHECK (cudaEventCreate (&e1));
  const uint32_t blocks = nthr / GPU_TPB;
  p.k->s1<<<blocks, GPU_TPB>>> (gops, 1, gstate, gtab, nthr, gN, 1, p.tpi, kc);
  CUDA_CHECK (cudaGetLastError ());
  CUDA_CHECK (cudaDeviceSynchronize ());
  uint32_t n = 1;
  float ms = 0;
  for (;;)
    {
      CUDA_CHECK (cudaEventRecord (e0));
      p.k->s1<<<blocks, GPU_TPB>>> (gops, n, gstate, gtab, nthr, gN, 1, p.tpi,
                                    kc);
      CUDA_CHECK (cudaEventRecord (e1));
      CUDA_CHECK (cudaEventSynchronize (e1));
      CUDA_CHECK (cudaEventElapsedTime (&ms, e0, e1));
      if (ms >= 20 || n >= ops.size ())
        break;
      uint32_t next = (uint32_t) (n * 30.0 / (ms > 0.1 ? ms : 0.1));
      n = next > 2 * n ? std::min<uint32_t> (next, ops.size ()) : 2 * n;
      n = std::min<uint32_t> (n, ops.size ());
    }
  CUDA_CHECK (cudaEventDestroy (e0));
  CUDA_CHECK (cudaEventDestroy (e1));
  CUDA_CHECK (cudaFree (gops));
  CUDA_CHECK (cudaFree (gstate));
  CUDA_CHECK (cudaFree (gtab));
  CUDA_CHECK (cudaFree (gN));
  return ms / 1000.0 / ((double) n * 13 * p.curves);
}

/* the shape for an N of BITS bits and REQ curves (0: fill the GPU);
   NULL if no kernel */
static const edw_plan_t *
edw_plan (size_t bits, uint32_t req, int verbose)
{
  const uint32_t n_min = n_min_of (bits);
  /* GMPECM_EDW_KERNEL=TPI[:L] forces a shape */
  const char *env = getenv ("GMPECM_EDW_KERNEL");
  uint32_t force_tpi = 0, force_L = 0;
  if (env != NULL && sscanf (env, "%u:%u", &force_tpi, &force_L) < 1)
    force_tpi = 0;
  for (size_t i = 0; i < edw_plans.size (); i++)
    if (edw_plans[i].n_min == n_min && edw_plans[i].req_curves == req
        && edw_plans[i].ftpi == force_tpi && edw_plans[i].fL == force_L)
      return &edw_plans[i];
  if (bits > gpu_edw_max_bits ())
    return NULL;
  std::vector<edw_plan_t> cand;
  for (uint32_t tpi = 1; tpi <= 32; tpi *= 2)
    {
      if (force_tpi && tpi != force_tpi)
        continue;
      uint32_t L0 = (n_min + tpi - 1) / tpi;
      if (force_L)
        {
          if (force_L < L0)
            continue;
          L0 = force_L;
        }
      else if (tpi > 1 && L0 < 2 && n_min > 1)
        continue;
      /* solo: L and L + 1 (the even/odd forms differ) */
      const uint32_t nL = tpi == 1 && !force_L ? 2 : 1;
      for (uint32_t L = L0; L < L0 + nL; L++)
        {
          const gpu_edw_fns *k = edw_kernels (tpi, L);
          if (k == NULL)
            continue;
          edw_plan_t p;
          p.n_min = n_min;
          p.req_curves = req;
          p.ftpi = force_tpi;
          p.fL = force_L;
          p.tpi = tpi;
          p.L = L;
          p.k = k;
          p.curves = req ? req : edw_fill (k, tpi);
          cand.push_back (p);
        }
      /* a distributed shape is never better than solo when solo fits in
         few limbs; keep the search as the stage-1 planner's */
    }
  if (cand.empty ())
    return NULL;
  size_t best = 0;
  if (cand.size () > 1)
    {
      double bt = 0;
      for (size_t i = 0; i < cand.size (); i++)
        {
          double t = edw_time_plan (cand[i]);
          if (verbose >= OUTPUT_VERBOSE)
            outputf (OUTPUT_VERBOSE, "GPU: Edwards kernel TPI=%u L=%u (%u bits):"
                     " %u curves, %.3g us per curve-bit\n", cand[i].tpi,
                     cand[i].L, 32 * cand[i].tpi * cand[i].L, cand[i].curves,
                     t * 1e6);
          if (i == 0 || t < bt)
            {
              best = i;
              bt = t;
            }
        }
    }
  edw_plans.push_back (cand[best]);
  return &edw_plans.back ();
}

extern "C"
unsigned
gpu_edw_default_curves (size_t bits)
{
  const edw_plan_t *p = edw_plan (bits, 0, 0);
  return p == NULL ? 0 : p->curves;
}

/* device words per curve, besides the table: pts 3, state 3, scr 9, tree
   2 numbers (level 0 and the levels above, <= 2 cnt) */
static size_t
edw_words_per_curve (uint32_t n, int w)
{
  return ((size_t) 3 * ((size_t) 1 << (w - 2)) + 17) * n;
}

/* run KERNEL (j0, j1) over [0, nent) in paced launches (~100 ms each, the
   first of 8 entries); DOWN: from the top down */
template<class F>
static void
edw_paced (uint32_t nent, bool down, F kernel, float *max_ms)
{
  cudaEvent_t a, b;
  CUDA_CHECK (cudaEventCreate (&a));
  CUDA_CHECK (cudaEventCreate (&b));
  uint64_t want = 8;
  uint32_t done = 0;
  while (done < nent)
    {
      uint32_t c = (uint32_t) std::min<uint64_t> (want, nent - done);
      CUDA_CHECK (cudaEventRecord (a));
      if (down)
        kernel (nent - done - c, nent - done);
      else
        kernel (done, done + c);
      CUDA_CHECK (cudaGetLastError ());
      CUDA_CHECK (cudaEventRecord (b));
      CUDA_CHECK (cudaEventSynchronize (b));
      float ms;
      CUDA_CHECK (cudaEventElapsedTime (&ms, a, b));
      *max_ms = std::max (*max_ms, ms);
      done += c;
      want = gpu_pace (want, c, ms, done == nent);
    }
  CUDA_CHECK (cudaEventDestroy (a));
  CUDA_CHECK (cudaEventDestroy (b));
}

extern "C"
size_t
gpu_edw_bytes_per_curve (size_t bits, int w)
{
  const edw_plan_t *p = edw_plan (bits, 0, 0);
  uint32_t n = p != NULL ? p->tpi * p->L : n_min_of (bits);
  return 4 * edw_words_per_curve (n, w);
}

static size_t
edw_free_mem (void)
{
  size_t fr = 0, tot = 0;
  CUDA_CHECK (cudaMemGetInfo (&fr, &tot));
  /* GMPECM_EDW_MEM=bytes: pretend that this much is free (tests of the
     sub-batches and of the window choice) */
  const char *env = getenv ("GMPECM_EDW_MEM");
  if (env != NULL && strtoull (env, NULL, 10) > 0)
    fr = std::min<size_t> (fr, strtoull (env, NULL, 10) + ((size_t) 64 << 20));
  /* leave room for the context's own allocations and fragmentation */
  size_t margin = (size_t) 64 << 20;
  fr = fr > margin ? fr - margin : 0;
  return (size_t) (fr * 0.95);
}

extern "C"
int
gpu_edw_choose_w (size_t bits, unsigned ncurves, size_t free_mem)
{
  if (free_mem == 0)
    free_mem = edw_free_mem ();
  for (int w = 12; w > GPU_EDW_MIN_W; w--)
    if ((size_t) ncurves * gpu_edw_bytes_per_curve (bits, w) <= free_mem)
      return w;
  return GPU_EDW_MIN_W;
}

/* ----------------------------------------------------------- stage 1 */

/* curve number c (thread-interleaved, see gpu_edw_kernel.cuh) */
struct edw_layout {
  uint32_t tpi, L, nthr;
  void put (uint32_t *buf, uint32_t c, uint32_t inst, const mpz_t v) const
  {
    uint32_t t[GPU_SOLO_MAX_L * 32];
    gpu_to_limbs (t, tpi * L, v);
    for (uint32_t l = 0; l < tpi; l++)
      for (uint32_t k = 0; k < L; k++)
        buf[((size_t) c * L + k) * nthr + inst * tpi + l] = t[l * L + k];
  }
  void get (mpz_t v, const uint32_t *buf, uint32_t c, uint32_t inst) const
  {
    uint32_t t[GPU_SOLO_MAX_L * 32];
    for (uint32_t l = 0; l < tpi; l++)
      for (uint32_t k = 0; k < L; k++)
        t[l * L + k] = buf[((size_t) c * L + k) * nthr + inst * tpi + l];
    gpu_from_limbs (v, t, tpi * L);
  }
};

static bool
edw_ops_ok (const uint32_t *ops, size_t nops, int w)
{
  if (nops == 0 || (ops[0] >> GPU_EDW_OP_SHIFT) != 0
      || (ops[0] & (GPU_EDW_OP_NOADD | GPU_EDW_OP_NEG)) != 0)
    return false;
  const uint32_t nent = 1u << (w - 2);
  for (size_t o = 0; o < nops; o++)
    if (!(ops[o] & GPU_EDW_OP_NOADD)
        && ((ops[o] & GPU_EDW_OP_IDX) >= nent
            || (o > 0 && (ops[o] >> GPU_EDW_OP_SHIFT) == 0)))
      return false;
  return true;
}

extern "C"
int
gpu_edw_stage1 (mpz_t *X, mpz_t *Y, mpz_t *Z, mpz_t *factors,
                const mpz_t N, const mpz_t *x0, const mpz_t *y0,
                const mpz_t *d, unsigned ncurves,
                const uint32_t *ops, size_t nops, int w, int verbose,
                float *gputime, float *buildtime)
{
  if (gputime != NULL)
    *gputime = 0;
  if (buildtime != NULL)
    *buildtime = 0;
  if (mpz_cmp_ui (N, 1) <= 0 || mpz_even_p (N) || ncurves == 0
      || w < GPU_EDW_MIN_W || w > GPU_EDW_MAX_W || !edw_ops_ok (ops, nops, w))
    return GPU_EDW_ERR_ARG;
  const size_t bits = mpz_sizeinbase (N, 2);
  if (gpu_edw_max_bits () == 0)
    return GPU_EDW_ERR_NOKERNEL;
  if (bits > gpu_edw_max_bits ())
    return GPU_EDW_ERR_TOOBIG;
  const edw_plan_t *pp = edw_plan (bits, 0, verbose);
  if (pp == NULL)
    return GPU_EDW_ERR_NOKERNEL;
  const edw_plan_t p = *pp;
  const uint32_t tpi = p.tpi, L = p.L, n = tpi * L;
  const uint32_t per_block = GPU_TPB / tpi;
  const uint32_t nent = 1u << (w - 2);

  /* curves per sub-batch: what fits */
  const size_t fr = edw_free_mem ();
  const size_t wpc = edw_words_per_curve (n, w);
  size_t fit = fr / (4 * wpc);
  fit = fit / per_block * per_block;
  if (fit == 0)
    return GPU_EDW_ERR_NOMEM;
  const uint32_t batch = (uint32_t) std::min<size_t> (
      fit, round_up (ncurves, per_block));

  /* the op stream: doublings per op (op 0 is the starting point) */
  std::vector<uint64_t> dbl_before (nops + 1, 0);
  for (size_t o = 0; o < nops; o++)
    dbl_before[o + 1] = dbl_before[o] + (ops[o] >> GPU_EDW_OP_SHIFT);

  /* constants */
  mpz_t R, R2, Rinv, t, u, gg;
  mpz_inits (R, R2, Rinv, t, u, gg, NULL);
  mpz_setbit (R, 32 * (size_t) n);
  mpz_mod (R, R, N);
  mpz_mul (R2, R, R);
  mpz_mod (R2, R2, N);
  mpz_set_ui (Rinv, 0);
  mpz_setbit (Rinv, 32 * (size_t) n);
  if (!mpz_invert (Rinv, Rinv, N))
    assert (0);   /* N odd */
  const uint32_t np0 = gpu_find_np0 (N);
  gpu_edw_const kc;
  memset (&kc, 0, sizeof (kc));
  std::vector<uint32_t> hN (2 * n);   /* N, then R mod N */
  gpu_to_limbs (hN.data (), n, N);
  gpu_to_limbs (hN.data () + n, n, R);
  if (tpi == 1)
    {
      gpu_to_limbs (kc.N, n, N);
      mpz_mul_2exp (t, N, 1);
      gpu_to_limbs (kc.N2, n, t);
      mpz_mul_2exp (t, N, 2);
      gpu_to_limbs (kc.N4, n, t);
    }

  /* device buffers, sized for one sub-batch */
  const uint32_t nthr = batch * tpi;
  const size_t cs = (size_t) L * nthr;
  uint32_t *gpts, *gtab, *gscr, *gstate, *gN, *gops;
  CUDA_CHECK (cudaMalloc ((void **) &gpts, 3 * cs * 4));
  CUDA_CHECK (cudaMalloc ((void **) &gtab, (size_t) nent * 3 * cs * 4));
  CUDA_CHECK (cudaMalloc ((void **) &gscr, 9 * cs * 4));
  CUDA_CHECK (cudaMalloc ((void **) &gstate, 3 * cs * 4));
  CUDA_CHECK (cudaMalloc ((void **) &gN, 2 * n * 4));
  CUDA_CHECK (cudaMemcpy (gN, hN.data (), 2 * n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK (cudaMalloc ((void **) &gops, nops * 4));
  CUDA_CHECK (cudaMemcpy (gops, ops, nops * 4, cudaMemcpyHostToDevice));
  /* tree levels: level 0 has batch instances */
  std::vector<uint32_t> cnt;
  for (uint32_t c = batch;; c = (c + 1) / 2)
    {
      cnt.push_back (c);
      if (c == 1)
        break;
    }
  std::vector<uint32_t *> lev (cnt.size ());
  for (size_t l = 0; l < cnt.size (); l++)
    CUDA_CHECK (cudaMalloc ((void **) &lev[l], (size_t) cnt[l] * n * 4));

  cudaEvent_t e_start, e0, e1;
  CUDA_CHECK (cudaEventCreate (&e_start));
  CUDA_CHECK (cudaEventCreate (&e0));
  CUDA_CHECK (cudaEventCreate (&e1));
  float total_ms = 0, build_ms = 0, max_launch = 0;
  int nfound = 0;

  if (verbose >= OUTPUT_VERBOSE)
    {
      kernel_info ((const void *) p.k->s1, verbose);
      outputf (OUTPUT_VERBOSE, "GPU: Edwards stage 1, %u-bit arithmetic "
               "(TPI=%u, L=%u), %u curves in %u sub-batch(es) of %u, w=%d "
               "(table %.1f MB), input number is %zu bits\n", 32 * n, tpi, L,
               ncurves, (ncurves + batch - 1) / batch, batch, w,
               (double) nent * 3 * cs * 4 / 1048576.0, bits);
    }

  std::vector<uint32_t> h (3 * cs), hl0 ((size_t) batch * n);
  edw_layout lay = { tpi, L, nthr };
  edw_layout lay0 = { tpi, L, nthr };   /* level 0: same stride */
  const uint32_t blocks = nthr / GPU_TPB;

  for (uint32_t b0 = 0; b0 < ncurves; b0 += batch)
    {
      const uint32_t nb = std::min (batch, ncurves - b0);
      /* inputs, Montgomery form; padding instances repeat curve b0 */
      for (uint32_t i = 0; i < batch; i++)
        {
          uint32_t c = b0 + (i < nb ? i : 0);
          mpz_mod (t, x0[c], N);
          mpz_mul (t, t, R);
          mpz_mod (t, t, N);
          lay.put (h.data (), 0, i, t);
          mpz_mod (t, y0[c], N);
          mpz_mul (t, t, R);
          mpz_mod (t, t, N);
          lay.put (h.data (), 1, i, t);
          mpz_mul_2exp (t, d[c], 1);     /* k = 2d */
          mpz_mod (t, t, N);
          mpz_mul (t, t, R);
          mpz_mod (t, t, N);
          lay.put (h.data (), 2, i, t);
          mpz_set_ui (factors[c], 0);
        }
      CUDA_CHECK (cudaMemcpy (gpts, h.data (), 3 * cs * 4,
                              cudaMemcpyHostToDevice));
      CUDA_CHECK (cudaEventRecord (e_start));

      /* 1. build */
      const uint32_t top = ops[0] & GPU_EDW_OP_IDX;
      edw_paced (nent, false, [&] (uint32_t j0, uint32_t j1) {
          p.k->build<<<blocks, GPU_TPB>>> (gpts, gtab, gscr, gstate, lev[0],
                                           j0, j1, nent, top, nthr, gN,
                                           gN + n, np0, tpi, kc); },
        &max_launch);

      /* 2. inverses of the Q_last: tree up, host inversion, tree down */
      std::vector<char> bad (batch, 0);
      for (int round = 0;; round++)
        {
          for (size_t l = 1; l < cnt.size (); l++)
            {
              uint32_t th = round_up (cnt[l] * tpi, GPU_TPB);
              p.k->tree<<<th / GPU_TPB, GPU_TPB>>> (0, lev[l - 1], cnt[l - 1],
                                                    lev[l], cnt[l], gN, np0,
                                                    tpi, kc);
              CUDA_CHECK (cudaGetLastError ());
            }
          std::vector<uint32_t> topv (n);
          CUDA_CHECK (cudaMemcpy (topv.data (), lev.back (), n * 4,
                                  cudaMemcpyDeviceToHost));
          edw_layout lt = { tpi, L, tpi };
          lt.get (u, topv.data (), 0, 0);
          if (mpz_invert (t, u, N))
            {
              mpz_mul (t, t, R2);                /* (1/v) in Montgomery form */
              mpz_mod (t, t, N);
              lt.put (topv.data (), 0, 0, t);
              CUDA_CHECK (cudaMemcpy (lev.back (), topv.data (), n * 4,
                                      cudaMemcpyHostToDevice));
              break;
            }
          /* some curve's table has a Z = 0 mod a prime of N: find the
             curves, give them their gcd, take them out of the tree */
          assert (round < 2);
          CUDA_CHECK (cudaMemcpy (hl0.data (), lev[0], hl0.size () * 4,
                                  cudaMemcpyDeviceToHost));
          for (uint32_t i = 0; i < batch; i++)
            {
              lay0.get (u, hl0.data (), 0, i);
              mpz_gcd (gg, u, N);
              if (mpz_cmp_ui (gg, 1) != 0)
                {
                  if (i < nb && !bad[i])
                    {
                      mpz_set (factors[b0 + i], gg);
                      nfound++;
                      outputf (OUTPUT_VERBOSE, "GPU: Edwards curve %u: "
                               "table inversion gives factor %Zd\n", b0 + i,
                               gg);
                    }
                  bad[i] = 1;
                  lay0.put (hl0.data (), 0, i, R);
                }
            }
          CUDA_CHECK (cudaMemcpy (lev[0], hl0.data (), hl0.size () * 4,
                                  cudaMemcpyHostToDevice));
        }
      for (size_t l = cnt.size () - 1; l > 0; l--)
        {
          uint32_t th = round_up (cnt[l] * tpi, GPU_TPB);
          p.k->tree<<<th / GPU_TPB, GPU_TPB>>> (1, lev[l - 1], cnt[l - 1],
                                                lev[l], cnt[l], gN, np0, tpi,
                                                kc);
          CUDA_CHECK (cudaGetLastError ());
        }
      /* 3. affine entries */
      edw_paced (nent, true, [&] (uint32_t j0, uint32_t j1) {
          p.k->norm<<<blocks, GPU_TPB>>> (gtab, lev[0], gpts, j0, j1, nthr,
                                          gN, np0, tpi, kc); },
        &max_launch);
      CUDA_CHECK (cudaEventRecord (e1));
      CUDA_CHECK (cudaEventSynchronize (e1));
      float ms;
      CUDA_CHECK (cudaEventElapsedTime (&ms, e_start, e1));
      build_ms += ms;

      /* 4. the op stream, ~100 ms launches */
      float run_ms = 0;
      uint64_t want = 16;
      size_t o = 1;
      while (o < nops)
        {
          size_t e = o + 1;
          while (e < nops && dbl_before[e + 1] - dbl_before[o] <= want)
            e++;
          const uint64_t used = dbl_before[e] - dbl_before[o];
          CUDA_CHECK (cudaEventRecord (e0));
          p.k->s1<<<blocks, GPU_TPB>>> (gops + o, (uint32_t) (e - o), gstate,
                                        gtab, nthr, gN, np0, tpi, kc);
          CUDA_CHECK (cudaGetLastError ());
          CUDA_CHECK (cudaEventRecord (e1));
          CUDA_CHECK (cudaEventSynchronize (e1));
          CUDA_CHECK (cudaEventElapsedTime (&ms, e0, e1));
          run_ms += ms;
          max_launch = std::max (max_launch, ms);
          want = gpu_pace (want, used, ms, e == nops);
          o = e;
        }
      CUDA_CHECK (cudaEventRecord (e1));
      CUDA_CHECK (cudaEventSynchronize (e1));
      CUDA_CHECK (cudaEventElapsedTime (&ms, e_start, e1));
      total_ms += ms;

      /* results */
      CUDA_CHECK (cudaMemcpy (h.data (), gstate, 3 * cs * 4,
                              cudaMemcpyDeviceToHost));
      for (uint32_t i = 0; i < nb; i++)
        {
          const uint32_t c = b0 + i;
          if (bad[i])
            {
              mpz_set_ui (X[c], 0);
              mpz_set_ui (Y[c], 0);
              mpz_set_ui (Z[c], 0);
              continue;
            }
          mpz_t *out[3] = { &X[c], &Y[c], &Z[c] };
          for (int q = 0; q < 3; q++)
            {
              lay.get (*out[q], h.data (), q, i);
              mpz_mul (*out[q], *out[q], Rinv);
              mpz_mod (*out[q], *out[q], N);
            }
        }
    }

  if (verbose >= OUTPUT_VERBOSE)
    outputf (OUTPUT_VERBOSE, "GPU: Edwards stage 1 took %.0f ms of GPU time "
             "(table build %.1f ms, longest launch %.0f ms)\n", total_ms,
             build_ms, max_launch);
  if (gputime != NULL)
    *gputime = total_ms;
  if (buildtime != NULL)
    *buildtime = build_ms;

  for (size_t l = 0; l < lev.size (); l++)
    CUDA_CHECK (cudaFree (lev[l]));
  CUDA_CHECK (cudaFree (gpts));
  CUDA_CHECK (cudaFree (gtab));
  CUDA_CHECK (cudaFree (gscr));
  CUDA_CHECK (cudaFree (gstate));
  CUDA_CHECK (cudaFree (gN));
  CUDA_CHECK (cudaFree (gops));
  CUDA_CHECK (cudaEventDestroy (e_start));
  CUDA_CHECK (cudaEventDestroy (e0));
  CUDA_CHECK (cudaEventDestroy (e1));
  mpz_clears (R, R2, Rinv, t, u, gg, NULL);
  return nfound;
}
