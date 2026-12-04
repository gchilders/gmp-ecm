/* gpu_eds.h: EDS-BGS stage 2 (eds2.c) on the GPU, for a batch of curves
   on one N.  Work in progress (gpu_dev/eds_plan.md, Phase 3): curve
   setup, psi_single, progressions, the R_k table (E1-E2), the shift as an
   RNS middle product (E3) and the stage 2 from them (E4).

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

#ifndef _GPU_EDS_H
#define _GPU_EDS_H 1

#include <stdint.h>
#include <stddef.h>
#include <gmp.h>

#ifdef __cplusplus
extern "C" {
#endif

/* EDS-BGS stage 2 (eds2.c) for CURVES curves of N: curve i is the point
   (X[i], Y[i]) on y^2 = x^3 + A[i] x + b (canonical mod N).  PROD[i] <-
   eds2.c's "EDS product" for D and giant steps M0 .. M1 (eds_plan), i.e.
   prod_{home m} Theta_Z((2m+1)D/2) times the final-shift outputs; DEAD[i]
   = 1 if an inversion failed for curve i (PROD[i] is then meaningless:
   rerun it on the CPU).  L: the CPU plan's final-shift transform length
   (the GPU may use another; the product does not depend on it).
   STOP_ASAP (or NULL) is polled between batches and final-shift blocks.
   Returns 0; -1 if it cannot run (N too large, D unsuitable, no memory, an
   inversion that fails for no single curve); 2 if STOP_ASAP said stop. */
int gpu_eds_stage2 (mpz_t *prod, int *dead, mpz_t *x, mpz_t *y, mpz_t *a,
                    const mpz_t N, uint32_t curves, int64_t D, int64_t m0,
                    int64_t m1, unsigned long l, float *gputime, int verbose,
                    int (*stop_asap) (void));

/* The longest final-shift transform gpu_eds_stage2 has for N (2^18, or
   less for large N): eds_plan's LMAX, so that D's phi fits it.  No GPU
   needed. */
unsigned long gpu_eds_lmax (const mpz_t N);

/* The final shift's transform length for N and PHI when the plan asks for
   the longest: gpu_eds_lmax, or shorter if phi + 2 is longer (blocked, with
   more NTT primes); 0 if it cannot run.  No GPU needed. */
unsigned long gpu_eds_final_lmax (const mpz_t N, int64_t phi);

/* 1 if gpu_eds_stage2 can run for N, D and L with CURVES curves on the
   current GPU (D, the size of N, and memory for batches of at least
   min (CURVES, CBMIN) curves), else 0.  The device must be initialized. */
int gpu_eds_check (const mpz_t N, int64_t D, unsigned long l,
                   uint32_t curves, uint32_t cbmin);

#ifdef __cplusplus
}

struct gpu_eds;

/* Context for C curves mod N (shape: TPI threads x L limbs, 0 = automatic).
   NULL if N is too large for the kernels built. */
gpu_eds *gpu_eds_create (const mpz_t N, int C, int verbose, uint32_t tpi = 0,
                         uint32_t L = 0);
void gpu_eds_destroy (gpu_eds *E);

/* Weierstrass points (x, y) on y^2 = x^3 + a x + b (canonical mod N, C of
   each): b, psi_2 .. psi_5 and 1/(2y).  Returns the number of curves dead
   (a non-invertible element) so far. */
int gpu_eds_setup (gpu_eds *E, mpz_t *x, mpz_t *y, mpz_t *a);

/* Per-curve state: 1 if curve c is dead (its results are meaningless). */
int gpu_eds_dead (const gpu_eds *E, int c);

/* ---- for tests (results canonical mod N, curve-major) ---- */

/* OUT[c * 6 + i] = b, psi_2, psi_3, psi_4, psi_5, 1/(2y) of curve c */
void gpu_eds_get_curve (gpu_eds *E, mpz_t *out);

/* OUT[c * NK + j] = psi_{K[j]} of curve c */
void gpu_eds_psi (gpu_eds *E, const int64_t *k, int nk, mpz_t *out);

/* OUT[c * L + j] = psi_{e + j step}, INV the inverses (if not NULL).
   Returns 0, or -1 if the progression passes through index 0. */
int gpu_eds_prog (gpu_eds *E, int64_t e, int64_t step, size_t L, mpz_t *out,
                  mpz_t *inv);

/* The R_k table for D: OUT[c * NMAX + k] = 1/prod_{d=1..k} psi_{dD} */
int gpu_eds_IF (gpu_eds *E, int64_t D, size_t nmax, mpz_t *out);

/* eds2.c's shift: OUT[c * M + i] = Theta_S[w0 + iD], i < M, from
   T[c * N1 + j] = Theta_S[v0 + jD], j < N1 (any values: the same formula).
   Returns 0, or -1 for eds2.c's errors. */
int gpu_eds_shift (gpu_eds *E, int64_t D, const mpz_t *T, size_t n1,
                   int64_t v0, int64_t w0, size_t M, mpz_t *out);

#endif /* __cplusplus */

#endif /* _GPU_EDS_H */
