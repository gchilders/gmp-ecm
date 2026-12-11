/* gpu_edw.h: GPU stage 1 on twisted Edwards curves (a = -1), plain C API.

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

/* Stage 1 [s] P on curves  -x^2 + y^2 = 1 + d x^2 y^2  (mod N), one curve
 * per (x0[i], y0[i], d[i]), all with the same N and the same scalar s.
 *
 * Typical use (the device is selected and initialised first, exactly as for
 * gpu_ecm_stage1: select_and_init_GPU (device, &curves, verbose) of
 * cudacommon.h):
 *
 *     unsigned nc = curves ? curves : gpu_edw_default_curves (bits);
 *     int w = gpu_edw_choose_w (bits, nc, 0);
 *     size_t nops;
 *     uint32_t *ops = gpu_edw_recode (s, w, &nops);
 *     int r = gpu_edw_stage1 (X, Y, Z, f, N, x0, y0, d, nc, ops, nops, w,
 *                             verbose, &ms, &build_ms);
 *     free (ops);
 *
 * SCALAR FORMAT ("op stream", owned by gpu_edw_recode).  s > 0 is written
 * as  s = (...((e_0 2^n_1 + e_1) 2^n_2 + e_2) ...) 2^n_m + e_m  with odd
 * digits |e_k| < 2^(w-1) or e_k = 0, one 32-bit word per k (most
 * significant first):
 *     bits 16..31  n_k, doublings before the addition of e_k (0 .. 65535)
 *     bit 13       GPU_EDW_OP_NOADD: e_k = 0 (doublings only)
 *     bit 12       GPU_EDW_OP_NEG: e_k < 0
 *     bits 0..11   idx = (|e_k| - 1) / 2, which must be < 2^(w-2)
 * ops[0] is the leading digit: n_0 = 0, e_0 > 0 (an addition); every
 * later addition has n_k >= 1 (the kernel takes the T coordinate the
 * addition needs from the doubling just before it).  The table
 * on the GPU holds the 2^(w-2) points P, 3P, ..., (2^(w-1) - 1) P.
 * gpu_edw_recode writes the width-w NAF of s in this form (any stream that
 * follows the rules gives the right [s] P).  s = 1 gives one op.
 *
 * RESULTS.  gpu_edw_stage1 returns, for every curve i, the projective point
 * [s] P_i = (X[i] : Y[i] : Z[i]) as canonical residues mod N (the caller
 * takes gcd (Z, N), or x = X/Z, y = Y/Z for stage 2), and factors[i] = 0.
 * Exception: if the batched inversion that makes curve i's table affine
 * meets a non-invertible element (some multiple jP, j < 2^(w-1), has
 * Z = 0 modulo a prime of N), then factors[i] = gcd (that product, N)
 * (> 1, possibly N itself) and X[i] = Y[i] = Z[i] = 0; the other curves of
 * the batch are unaffected.  All mpz_t outputs must be initialised.
 *
 * Inputs: 0 <= x0[i], y0[i], d[i] < N (reduced mod N if not), on the curve
 * (not checked); N odd, > 1, at most gpu_edw_max_bits () bits. */

#ifndef _GPU_EDW_H
#define _GPU_EDW_H 1

#include <stddef.h>
#include <stdint.h>
#include <gmp.h>

#define GPU_EDW_OP_NOADD 0x2000u
#define GPU_EDW_OP_NEG   0x1000u
#define GPU_EDW_OP_IDX   0x0fffu
#define GPU_EDW_OP_SHIFT 16
#define GPU_EDW_MIN_W 2
#define GPU_EDW_MAX_W 14

/* return codes of gpu_edw_stage1 (>= 0: success, the number of curves
   whose factors[i] was set by a failed table inversion) */
#define GPU_EDW_ERR_NOKERNEL -1   /* no kernel for this size in this build */
#define GPU_EDW_ERR_TOOBIG   -2   /* N above gpu_edw_max_bits () */
#define GPU_EDW_ERR_NOMEM    -3   /* not even one block of curves fits */
#define GPU_EDW_ERR_ARG      -4   /* bad N, w, op stream or curve count */

#ifdef __cplusplus
extern "C" {
#endif

/* Largest N (bits) with an Edwards kernel in this build; 0 if the build has
   none (GPU_NO_EDW).  Solo kernels: 1020 bits; distributed: 24572 bits
   (16380 in a GPU_KSETS=dev build). */
size_t gpu_edw_max_bits (void);

/* Curves that fill the GPU for an N of BITS bits (the timed shape's
   occupancy; a multiple of the block's curve count), 0 if no kernel. */
unsigned gpu_edw_default_curves (size_t bits);

/* Window for NCURVES curves of BITS bits: the largest w <= 12 whose table
   (2^(w-2) entries x 3 numbers per curve) fits in FREE_MEM bytes of device
   memory with the rest of the batch (FREE_MEM = 0: the device's free
   memory now).  At least GPU_EDW_MIN_W; if even that does not fit,
   gpu_edw_stage1 runs the curves in sub-batches. */
int gpu_edw_choose_w (size_t bits, unsigned ncurves, size_t free_mem);

/* Device bytes gpu_edw_stage1 needs per curve at window W for BITS bits
   (table and state), for the caller's own memory plans. */
size_t gpu_edw_bytes_per_curve (size_t bits, int w);

/* The op stream (format above) of the width-W NAF of S > 0, malloc'ed
   (free () it); *NOPS gets its length.  If NDBL / NADD are not NULL they
   get the numbers of doublings and of additions (excluding op 0).  NULL if
   s <= 0 or W is outside [GPU_EDW_MIN_W, GPU_EDW_MAX_W]. */
uint32_t *gpu_edw_recode (const mpz_t s, int w, size_t *nops,
                          uint64_t *ndbl, uint64_t *nadd);

/* Stage 1 (see the top of this file).  W is the window the op stream was
   recoded with.  GPUTIME (ms, may be NULL): GPU time of the whole call;
   BUILDTIME (ms, may be NULL): of it, the table build and normalisation.
   VERBOSE: OUTPUT_* level as for gpu_ecm_stage1. */
int gpu_edw_stage1 (mpz_t *X, mpz_t *Y, mpz_t *Z, mpz_t *factors,
                    const mpz_t N, const mpz_t *x0, const mpz_t *y0,
                    const mpz_t *d, unsigned ncurves,
                    const uint32_t *ops, size_t nops, int w, int verbose,
                    float *gputime, float *buildtime);

/* SPECIAL-FORM INPUTS.  For N dividing F = 2^nb - 1 (BASE2 = -nb) or
   2^nb + 1 (BASE2 = +nb), nb >= 32, the op stream can run modulo F with
   the kernels of gpu_sp.cuh (Montgomery reduction without multiplies),
   solo, L_F = ceil ((nb + 4 or 5) / 32) <= 32 limbs; the results are the
   same residues mod N as the generic path's.  gpu_edw_sp_choose times
   that kernel against the generic plan for N (FORCE: no timing, -base2)
   and returns 1 if stage 1 should use it (one OUTPUT_VERBOSE line says
   which arithmetic is used), 0 otherwise (also when N does not divide F,
   F has no kernel, GMPECM_EDW_KERNEL forces a shape or the build has
   GPU_NO_EDW / GPU_NO_EDW_SP).  After a 1, the _sp functions below take
   BASE2 (0: the generic path, as the functions above). */
int gpu_edw_sp_choose (const mpz_t N, int base2, int force, int verbose);
unsigned gpu_edw_default_curves_sp (size_t bits, int base2);
int gpu_edw_choose_w_sp (size_t bits, int base2, unsigned ncurves,
                         size_t free_mem);
int gpu_edw_stage1_sp (mpz_t *X, mpz_t *Y, mpz_t *Z, mpz_t *factors,
                       const mpz_t N, const mpz_t *x0, const mpz_t *y0,
                       const mpz_t *d, unsigned ncurves,
                       const uint32_t *ops, size_t nops, int w, int verbose,
                       float *gputime, float *buildtime, int base2);

#ifdef __cplusplus
}
#endif

#endif /* _GPU_EDW_H */
