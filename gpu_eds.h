/* gpu_eds.h: EDS-BGS stage 2 (eds2.c) on the GPU, for a batch of curves
   on one N.  Work in progress (gpu_dev/eds_plan.md, Phase 3): it has the
   curve setup, psi_single, progressions, the R_k table (E1-E2) and the
   shift as an RNS middle product (E3).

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

#endif /* _GPU_EDS_H */
