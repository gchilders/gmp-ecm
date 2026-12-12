/* gpu_s2poly.cu: the polynomial (FFT) stage 2 on the GPU (see gpu_s2poly.h
   and gpu_dev/poly_stage2_design.md).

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

/* GMP-ECM's stage2() (stage2.c) curve by curve, every step on the GPU:
 *   roots f_i of F (gpu_roots), F = prod (x + f_i) and its product tree,
 *   1/F; for each of the k blocks the roots g of G, G = prod (x + g),
 *   H <- (G - F) H mod F (H = G - F for the first); the transposed
 *   evaluation gives H(-f_i) = prod (g - f_i) over all g, whose product
 *   (on the host) has a factor q of N when some prime of (B2min, B2] (times
 *   the Brent-Suyama polynomial) kills the point mod q.  The value at f_0
 *   is what GMP-ECM prints as "Product of G(f_i)", for comparison.
 *
 * B curves at a time, side by side in every launch (the roots, the
 * polynomial algorithms): one curve's polynomials of a few thousand
 * coefficients leave most of the GPU idle. */

#include "gpu_s2poly.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <time.h>

#include <gmp.h>
#include <cuda.h>

#include "cudacommon.h"
#include "gpu_common.cuh"
#include "gpu_rns.h"
#include "gpu_polyalg.h"
#include "gpu_roots.h"

#include "ecm.h"
#include "ecm-gpu.h"

/* GMPECM_S2POLY_PROF set (not 0): time the phases (synchronising after
   each, so without overlap) */
enum { PH_RSETUP, PH_RF, PH_TREE, PH_INV, PH_RG, PH_G, PH_MULMOD, PH_EVAL,
       PH_HOST, PH_COUNT };
static const char *s2p_phase[PH_COUNT] = {
  "roots setup", "roots of F", "F and tree", "1/F and prep", "roots of G",
  "G", "G H mod F", "evaluation", "product, gcd" };

struct s2p_prof {
  bool on;
  double t[PH_COUNT], last;
  s2p_prof () : on (false), last (0)
  {
    const char *e = getenv ("GMPECM_S2POLY_PROF");
    on = e != NULL && *e != 0 && strcmp (e, "0") != 0;
    for (double &x : t)
      x = 0;
    mark (-1);
  }
  void mark (int ph)
  {
    if (!on)
      return;
    CUDA_CHECK (cudaDeviceSynchronize ());
    timespec ts;
    clock_gettime (CLOCK_MONOTONIC, &ts);
    double now = ts.tv_sec + 1e-9 * ts.tv_nsec;
    if (ph >= 0)
      t[ph] += now - last;
    last = now;
  }
  void print (uint32_t curves)
  {
    if (!on)
      return;
    double tot = 0;
    for (double x : t)
      tot += x;
    printf ("GPU stage 2 phases (ms per curve):");
    for (int i = 0; i < PH_COUNT; i++)
      printf (" %s %.2f,", s2p_phase[i], t[i] * 1e3 / curves);
    printf (" total %.2f\n", tot * 1e3 / curves);
  }
};

/* Progress at -v (OUTPUT_VERBOSE), in the format of stage 1's lines
   ("..., ETA a + b = c seconds (~m ms/curves)").  The unit of work is one
   block of one curve: a curve's stage 2 is k + 2 units, the F part (roots
   of F, its tree, 1/F) one, each of the k blocks of G one, the evaluation
   and the products one; padding slots of a sub-batch are not counted.
   The ETA is wall time: elapsed * (all units / units done) - elapsed.
   Lines come at the points where the host already waits for the GPU (a
   block's roots of G return after their stream synchronises, the
   sub-batch's values are copied back): no synchronisation is added.  A
   line once a sub-batch ends ("curves d/n") or a block ends ("curves d/n, block
   b/k of the next m"), but only from S2P_PROG_FIRST seconds on and at
   most one per S2P_PROG_EVERY seconds: a short stage 2 prints none. */
#define S2P_PROG_FIRST 5.0
#define S2P_PROG_EVERY 10.0

static double
s2p_now ()
{
  timespec ts;
  clock_gettime (CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

struct s2p_progress {
  bool on;
  double t0, last, total;
  uint32_t curves;
  s2p_progress (int verbose, uint32_t todo, unsigned long k)
    : on (verbose >= OUTPUT_VERBOSE), t0 (s2p_now ()), last (0),
      total ((double) todo * (k + 2)), curves (todo) { }
  /* DONE units of TOTAL; true if a line is due (and then its tail is
     printed by eta ()) */
  bool due ()
  {
    if (!on)
      return false;
    const double now = s2p_now ();
    if (now - t0 < S2P_PROG_FIRST || (last > 0 && now - last
                                                  < S2P_PROG_EVERY))
      return false;
    last = now;
    return true;
  }
  void eta (double done)
  {
    const double el = last - t0;
    const double frac = std::min (1.0, done / std::max (total, 1.0));
    const double tot = frac > 0 ? el / frac : el;
    outputf (OUTPUT_VERBOSE, " (%.1f%%), ETA %.f + %.f = %.f seconds "
             "(~%.f ms/curves)\n", 100.0 * frac, tot - el, el, tot,
             1000.0 * tot / std::max (curves, 1u));
    fflush (stdout);
  }
};

/* a factor found in stage 2 is announced at once (gpu_s2_found_hook) */
static gpu_s2_found_fn s2_found_fn = NULL;
static void *s2_found_ctx = NULL;

extern "C" void
gpu_s2_found_hook (gpu_s2_found_fn fn, void *ctx)
{
  s2_found_fn = fn;
  s2_found_ctx = ctx;
}

static void
s2p_found (uint32_t c)
{
  if (s2_found_fn != NULL)
    s2_found_fn (s2_found_ctx, c);
}

static int
s2p_lg (unsigned long dF)
{
  int l = 0;
  while ((1ul << l) < dF)
    l++;
  return l;
}

int
gpu_ecm_stage2_poly_supported (const mpz_t N, unsigned long dF)
{
  if (dF == 0 || (dF & (dF - 1)) != 0
      || mpz_sizeinbase (N, 2) > gpu_roots_max_bits ())
    return 0;
  /* products of length 2 dF: enough NTT primes of order 2 dF, or of a
     lower order with twisted transforms (gpu_rns.cu) */
  const int l = s2p_lg (dF);
  gpu_rns *R = gpu_rns_create (N, l + 1, 1);
  int ok = gpu_rns_lg (R) >= l + 1;
  gpu_rns_destroy (R);
  return ok;
}

/* Device bytes of a batch of B curves, from the allocations themselves:
   *FIXED the part that does not grow with B (an upper bound), the return
   value the bytes per curve, for NL limbs and P primes (LGOK: products of
   length 2 dF possible, gpu_polyalg_create's transforms of I and F).  Per
   curve: here 7 + l numbers of dF coefficients (gpu_ecm_stage2_poly
   below); gpu_polyalg_create's PA_NTMP scratch of 2 dF, its transforms of
   I (P 2^(l+1) words), of x^n + F (P 2^l) and Tprep (P dF); the RNS scratch
   reserved for the tree cache (4 P dF); the roots' numerators,
   denominators and inversion tree (3 dF numbers of RW words),
   constants, and the fixed-base table (window 4 with coefficients below
   2^(64 |S|), or a wider window within gpu_roots.cu's RT_WCAP: 2 dF
   numbers, at least 1 MB).  Fixed: the progression tables (at most 256
   instances per SM beyond one per curve, gpu_roots.cu rt_nr_target, S + 1
   points each for F and G), the roots' NTT scratch and 64 MB for the rest
   (the RNS and NTT tables, the host-side copies' staging, kernels), plus
   the twisted transforms' tables (TW of them, gpu_rns.cu: two of 2^14
   words per prime each), plus the local memory the roots kernels' launches
   reserve (gpu_roots_local_bytes: not yet out of the free memory when the
   batches are sized). */
static double
s2p_bytes (const mpz_t N, unsigned long dF, int S, double nl, double P,
           bool lgok, int tw, double rw, double *fixed)
{
  const double n = (double) dF, l = s2p_lg (dF);
  const double s = std::abs (S);
  int dev, sm = 1;
  CUDA_CHECK (cudaGetDevice (&dev));
  CUDA_CHECK (cudaDeviceGetAttribute (&sm, cudaDevAttrMultiProcessorCount,
                                      dev));
  double curve = (7 + std::max (l, 1.0)) * n * nl * 4
                 + 6 * 2 * n * nl * 4
                 + (lgok ? 3 * P * n * 4 : 0)
                 + P * n * 4
                 + 4 * P * n * 4
                 + (3 * n + 64 + 9) * rw * 4
                 + std::max (16 * s * 15 * 4 * rw * 4,     /* w <= 4 */
                             std::max (1048576.0, 2 * n * rw * 4))
                 + 2 * (s + 1) * 4 * rw * 4;    /* its own instance */
  *fixed = 2 * (s + 1) * 4 * rw * 4 * (256.0 * sm + 128)
           + (double) gpu_roots_scratch_bytes (N)
           + (double) gpu_roots_local_bytes (N) + 64e6
           + 2.0 * tw * P * 16384 * 4;
  return curve;
}

/* what the batch leaves free on the device: the tree cache's margin */
static double
s2p_margin (size_t total_mem)
{
  /* total / 20 (at most 1 GB on large cards) + 256 MB */
  return (double) std::min (total_mem / 20, (size_t) 1 << 30)
         + (double) ((size_t) 256 << 20);
}

unsigned long
gpu_ecm_stage2_poly_fit (const mpz_t N, unsigned long dF, int S)
{
  size_t free_mem, total_mem;
  CUDA_CHECK (cudaMemGetInfo (&free_mem, &total_mem));
  unsigned long d = 1;
  while (2 * d <= dF)
    d *= 2;
  if (mpz_sizeinbase (N, 2) > gpu_roots_max_bits ())
    return 0;
  for (; d >= 1; d /= 2)
    {
      /* the memory model of the batches (s2p_batch) for one curve, an
         upper bound, with the roots' numbers at the largest shape they
         can have (the batches count them at gpu_roots_words, 10-20 %
         more in all), and without the tree cache's margin: one curve at
         a time runs in what is left (256 MB for the rest) */
      const int l = s2p_lg (d);
      gpu_rns *R = gpu_rns_create (N, l + 1, 1);
      const bool ok = gpu_rns_lg (R) >= l + 1;
      double fixed = 0, per = 0;
      if (ok)
        per = s2p_bytes (N, d, S, gpu_rns_limbs (R), gpu_rns_primes (R),
                         true, gpu_rns_lg (R) - gpu_rns_native_lg (R),
                         (double) gpu_roots_shape_words (N), &fixed);
      gpu_rns_destroy (R);
      if (ok && fixed + per + (double) ((size_t) 256 << 20)
                <= (double) free_mem)
        return d;
    }
  return 0;
}

/* Curves per batch: as many as the free memory holds (less the margin the
   tree cache leaves), in batches of equal size; GMPECM_S2POLY_BATCH sets
   the largest batch (still within memory).  Larger batches fill the GPU
   better (more curves per launch, fewer progressions per curve for the
   roots).  The memory left after the largest batch goes to the tree
   cache. */
static uint32_t
s2p_batch (const mpz_t N, unsigned long dF, int S, const gpu_rns *R,
           uint32_t curves, double *model)
{
  size_t free_mem, total_mem;
  CUDA_CHECK (cudaMemGetInfo (&free_mem, &total_mem));
  double fixed, per = s2p_bytes (N, dF, S, gpu_rns_limbs (R),
                                 gpu_rns_primes (R),
                                 s2p_lg (dF) + 1 <= gpu_rns_lg (R),
                                 gpu_rns_lg (R) - gpu_rns_native_lg (R),
                                 (double) gpu_roots_words (N), &fixed);
  const double margin = s2p_margin (total_mem);
  double room = (double) free_mem - margin - fixed;
  uint32_t bmax = room >= per ? (uint32_t) std::min (room / per, 1e6) : 1;
  const char *env = getenv ("GMPECM_S2POLY_BATCH");
  if (env != NULL && atoi (env) > 0)
    bmax = std::min (bmax, (uint32_t) atoi (env));
  bmax = std::max (1u, bmax);
  /* equal batches: no batch padded with repeats */
  const uint32_t nb = (curves + bmax - 1) / bmax;
  const uint32_t B = (curves + nb - 1) / nb;
  outputf (OUTPUT_VERBOSE, "GPU stage 2: %.1f MB per curve, %.0f MB "
           "fixed (%.0f MB the roots kernels' local memory), %.0f MB free: "
           "at most %u curves, %u batches of %u\n",
           per / 1048576.0, fixed / 1048576.0,
           gpu_roots_local_bytes (N) / 1048576.0, free_mem / 1048576.0,
           bmax, nb, B);
  *model = fixed + B * per;
  return B;
}

int
gpu_ecm_stage2_poly (mpz_t *xs, int *array_found, mpz_t *As, const mpz_t N,
                     int S, unsigned long d1, unsigned long d2,
                     const mpz_t i0, unsigned long dF, unsigned long k,
                     uint32_t curves, float *gputime, int verbose)
{
  *gputime = 0;
  if (!gpu_ecm_stage2_poly_supported (N, dF))
    {
      outputf (OUTPUT_ERROR, "GPU: Error, no polynomial stage 2 for this "
               "size of N and dF = %lu\n", dF);
      return ECM_ERROR;
    }
  const int l = s2p_lg (dF);
  size_t free0, total0;
  CUDA_CHECK (cudaMemGetInfo (&free0, &total0));
  gpu_rns *R = gpu_rns_create (N, l + 1, 1);
  double model;
  const uint32_t B = s2p_batch (N, dF, S, R, curves, &model);
  const int nl = gpu_rns_limbs (R);
  gpu_polyalg *PA = gpu_polyalg_create (R, dF, B);
  gpu_roots *RT = gpu_roots_create (N, 0, 0, S, d1, d2, i0, dF, k, nl, B, 0);
  if (RT == NULL)
    {
      gpu_polyalg_destroy (PA);
      gpu_rns_destroy (R);
      outputf (OUTPUT_ERROR, "GPU: Error, no roots of F and G for these "
               "parameters\n");
      return ECM_ERROR;
    }

  /* the low levels of the product trees in Z/N, up to the degree where
     the transforms through RNS take over (gpu_roots_zn_max;
     GMPECM_S2POLY_LOWMAX and GMPECM_S2POLY_MPMAX override) */
  {
    const size_t zmax = gpu_roots_zn_max (RT);
    const char *env = getenv ("GMPECM_S2POLY_LOWMAX");
    gpu_polyalg_lowmul (PA, gpu_roots_tree, RT,
                        env != NULL ? (size_t) atoi (env) : zmax);
    env = getenv ("GMPECM_S2POLY_MPMAX");
    gpu_polyalg_lowmp (PA, gpu_roots_mp, RT,
                       env != NULL ? (size_t) atoi (env) : zmax);
  }

  const size_t bytes = (size_t) B * dF * nl * 4;
  uint32_t *d_R[2], *d_F, *d_I, *d_H, *d_G, *d_V;
  std::vector<uint32_t *> tree (l > 0 ? l : 1);
  CUDA_CHECK (cudaMalloc ((void **) &d_R[0], bytes));
  CUDA_CHECK (cudaMalloc ((void **) &d_R[1], bytes));
  CUDA_CHECK (cudaMalloc ((void **) &d_F, bytes));
  CUDA_CHECK (cudaMalloc ((void **) &d_I, bytes));
  CUDA_CHECK (cudaMalloc ((void **) &d_H, bytes));
  CUDA_CHECK (cudaMalloc ((void **) &d_G, bytes));
  CUDA_CHECK (cudaMalloc ((void **) &d_V, bytes));
  for (uint32_t *&p : tree)
    CUDA_CHECK (cudaMalloc ((void **) &p, bytes));

  /* Keep F's tree transforms for the transposed evaluation in what memory
     is left (GMPECM_S2POLY_TREECACHE=0: none), after the largest scratch
     space (a product of B pairs of length 2 dF: 4 B P dF words) and a
     margin */
  {
    const char *env = getenv ("GMPECM_S2POLY_TREECACHE");
    if (env == NULL || atoi (env) != 0)
      {
        gpu_rns_reserve (R, (size_t) 4 * B * gpu_rns_primes (R) * dF);
        size_t free_mem, total_mem;
        CUDA_CHECK (cudaMemGetInfo (&free_mem, &total_mem));
        outputf (OUTPUT_VERBOSE, "GPU stage 2: %.0f MB allocated (estimate"
                 " %.0f MB)\n", (free0 - free_mem) / 1048576.0,
                 model / 1048576.0);
        const size_t margin = (size_t) s2p_margin (total_mem);
        gpu_polyalg_treecache (PA, free_mem > margin ? free_mem - margin : 0);
        CUDA_CHECK (cudaMemGetInfo (&free_mem, &total_mem));
        outputf (OUTPUT_VERBOSE, "GPU stage 2: F's tree transforms kept "
                 "for %d of %d levels; %.0f MB in use, %.0f MB free\n",
                 gpu_polyalg_kept (PA), l, (free0 - free_mem) / 1048576.0,
                 free_mem / 1048576.0);
      }
  }

  /* The roots of the next block of G are computed on their own stream
     while the polynomial work on the last ones runs (on stream 0): two
     buffers of roots; READ[x] marks the end of the work reading buffer x,
     which the roots must wait for before they overwrite it.
     GMPECM_S2POLY_NOOVERLAP: everything on stream 0. */
  cudaStream_t rstream = 0;
  if (getenv ("GMPECM_S2POLY_NOOVERLAP") == NULL)
    CUDA_CHECK (cudaStreamCreateWithFlags (&rstream, cudaStreamNonBlocking));
  gpu_roots_stream (RT, rstream);
  cudaEvent_t read[2];
  CUDA_CHECK (cudaEventCreateWithFlags (&read[0], cudaEventDisableTiming));
  CUDA_CHECK (cudaEventCreateWithFlags (&read[1], cudaEventDisableTiming));

  if (gpu_rns_native_lg (R) < l + 1)
    outputf (OUTPUT_VERBOSE, "GPU stage 2: polynomial continuation, dF=%lu, "
             "k=%lu, %d NTT primes (of order 2^%d: transforms of 2^%d .. "
             "2^%d twisted), %u curves at a time\n", dF, k,
             gpu_rns_primes (R), gpu_rns_native_lg (R),
             gpu_rns_native_lg (R) + 1, l + 1, B);
  else
    outputf (OUTPUT_VERBOSE, "GPU stage 2: polynomial continuation, dF=%lu, "
             "k=%lu, %d NTT primes, %u curves at a time\n", dF, k,
             gpu_rns_primes (R), B);

  cudaEvent_t start, stop;
  CUDA_CHECK (cudaEventCreate (&start));
  CUDA_CHECK (cudaEventCreate (&stop));
  CUDA_CHECK (cudaEventRecord (start));

  std::vector<uint32_t> h ((size_t) B * std::max (dF, 2ul) * nl);
  mpz_t f, v, t;
  mpz_inits (f, v, t, NULL);
  /* the batch: curve indices (repeated to fill it), and shallow copies of
     their A and x for gpu_roots_curves */
  std::vector<uint32_t> idx;
  mpz_t *bA = new mpz_t[B], *bx = new mpz_t[B];
  int youpi = ECM_NO_FACTOR_FOUND;
  s2p_prof prof;
  uint32_t todo = 0;
  for (uint32_t c = 0; c < curves; c++)
    todo += array_found[c] == ECM_NO_FACTOR_FOUND;
  s2p_progress prog (verbose, todo, k);
  uint32_t next = 0, ndone = 0;
  for (;;)
    {
      /* the curves still to do, B at a time */
      idx.clear ();
      for (; next < curves && idx.size () < B; next++)
        if (array_found[next] == ECM_NO_FACTOR_FOUND)
          idx.push_back (next);
      if (idx.empty ())
        break;
      const size_t live = idx.size ();
      while (idx.size () < B)
        idx.push_back (idx[0]);
      /* a batch where a root meets a factor is redone without its curve */
      for (;;)
        {
          for (uint32_t b = 0; b < B; b++)
            {
              bA[b][0] = As[idx[b]][0];
              bx[b][0] = xs[idx[b]][0];
            }
          int cv = -1, found;
          prof.mark (-1);
          found = gpu_roots_curves (RT, bA, bx, f, &cv);
          prof.mark (PH_RSETUP);
          if (!found)
            found = gpu_roots_F (RT, d_R[0], f, &cv);
          prof.mark (PH_RF);
          int cur = 1;
          if (!found)
            {
              gpu_poly_from_roots (PA, d_F, tree.data (), d_R[0]);
              prof.mark (PH_TREE);
              gpu_poly_inverse (PA, d_I, d_F);
              gpu_poly_prepare (PA, d_F, d_I);
              prof.mark (PH_INV);
              CUDA_CHECK (cudaEventRecord (read[0], 0));
            }
          for (unsigned long b = 0; b < k && !found; b++)
            {
              /* overlaps the polynomial work queued so far */
              CUDA_CHECK (cudaStreamWaitEvent (rstream, read[cur], 0));
              found = gpu_roots_G (RT, d_R[cur], f, &cv);
              prof.mark (PH_RG);
              /* block b's roots are in (their stream synchronised): the
                 blocks before it are done or nearly */
              if (!found && b > 0 && prog.due ())
                {
                  outputf (OUTPUT_VERBOSE, "GPU stage 2: curves %u/%u, "
                           "block %lu/%lu of the next %u", ndone, todo, b,
                           k, (uint32_t) live);
                  prog.eta ((double) ndone * (k + 2)
                            + (double) live * (1 + b));
                }
              if (!found)
                {
                  gpu_poly_from_roots (PA, d_G, NULL, d_R[cur]);
                  prof.mark (PH_G);
                  gpu_poly_mulmod (PA, d_H, d_G, b == 0);
                  prof.mark (PH_MULMOD);
                  CUDA_CHECK (cudaEventRecord (read[cur], 0));
                  cur ^= 1;
                }
            }
          if (!found)
            break;
          CUDA_CHECK (cudaDeviceSynchronize ());
          /* the factor of curve cv (or, if unknown, of the first curve) */
          const uint32_t c = idx[cv >= 0 ? cv : 0];
          mpz_set (xs[c], f);
          array_found[c] = ECM_FACTOR_FOUND_STEP2;
          youpi = ECM_FACTOR_FOUND_STEP2;
          s2p_found (c);
          uint32_t keep = B;
          for (uint32_t b = 0; b < B; b++)
            if (idx[b] != c)
              keep = b;
          if (keep == B)
            break;              /* no other curve in this batch */
          for (uint32_t b = 0; b < B; b++)
            if (idx[b] == c)
              idx[b] = idx[keep];
        }
      if (std::all_of (idx.begin (), idx.end (), [&] (uint32_t c)
                       { return array_found[c] != ECM_NO_FACTOR_FOUND; }))
        continue;

      /* the values H(-f_i) of every curve, and their products; the value
         at f_0 is what GMP-ECM prints */
      gpu_poly_tpeval (PA, d_V, d_H, tree.data ());
      prof.mark (PH_EVAL);
      CUDA_CHECK (cudaMemcpy2D (h.data (), nl * 4, d_V, dF * nl * 4, nl * 4,
                                B, cudaMemcpyDeviceToHost));
      gpu_poly_prodvals (PA, d_G, d_V);
      CUDA_CHECK (cudaMemcpy (h.data () + (size_t) B * nl, d_G,
                              (size_t) B * nl * 4, cudaMemcpyDeviceToHost));
      for (size_t b = 0; b < live; b++)
        {
          const uint32_t c = idx[b];
          if (array_found[c] != ECM_NO_FACTOR_FOUND
              || std::find (idx.begin (), idx.begin () + b, c)
                 != idx.begin () + b)
            continue;           /* found, or a repeat of a redone batch */
          gpu_from_limbs (v, &h[(B + b) * nl], nl);
          mpz_gcd (f, v, N);
          if (mpz_cmp_ui (f, 1) > 0)
            {
              mpz_set (xs[c], f);
              array_found[c] = ECM_FACTOR_FOUND_STEP2;
              youpi = ECM_FACTOR_FOUND_STEP2;
              s2p_found (c);
            }
          else
            {
              gpu_from_limbs (t, &h[b * nl], nl);
              mpz_mod (t, t, N);
              outputf (OUTPUT_RESVERBOSE, "Product of G(f_i) = %Zd\n", t);
            }
        }
      prof.mark (PH_HOST);
      ndone += live;
      if (ndone < todo && prog.due ())
        {
          outputf (OUTPUT_VERBOSE, "GPU stage 2: curves %u/%u", ndone, todo);
          prog.eta ((double) ndone * (k + 2));
        }
    }

  CUDA_CHECK (cudaEventRecord (stop));
  CUDA_CHECK (cudaEventSynchronize (stop));
  prof.print (curves);
  if (prof.on)
    printf ("GPU stage 2: F's tree transforms kept for %d levels\n",
            gpu_polyalg_kept (PA));
  CUDA_CHECK (cudaEventElapsedTime (gputime, start, stop));
  CUDA_CHECK (cudaEventDestroy (start));
  CUDA_CHECK (cudaEventDestroy (stop));

  delete[] bA;
  delete[] bx;
  mpz_clears (f, v, t, NULL);
  for (uint32_t *p : tree)
    CUDA_CHECK (cudaFree (p));
  CUDA_CHECK (cudaFree (d_R[0]));
  CUDA_CHECK (cudaFree (d_R[1]));
  CUDA_CHECK (cudaEventDestroy (read[0]));
  CUDA_CHECK (cudaEventDestroy (read[1]));
  gpu_roots_stream (RT, 0);
  if (rstream != 0)
    CUDA_CHECK (cudaStreamDestroy (rstream));
  CUDA_CHECK (cudaFree (d_F));
  CUDA_CHECK (cudaFree (d_I));
  CUDA_CHECK (cudaFree (d_H));
  CUDA_CHECK (cudaFree (d_G));
  CUDA_CHECK (cudaFree (d_V));
  gpu_roots_destroy (RT);
  gpu_polyalg_destroy (PA);
  gpu_rns_destroy (R);
  return youpi;
}
