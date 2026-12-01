/* gpu_kernels.h: registry of the GPU ECM kernels, one set per shape.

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

/* The kernels are templates on L (limbs per thread) and SOLO (one thread
   per curve).  Their instantiations are spread over the gpu_kset_*.cu files
   so that they compile in parallel; each file fills its part of the table
   below. */

#ifndef _GPU_KERNELS_H
#define _GPU_KERNELS_H 1

#include <stdint.h>
#include "gpu_common.cuh"

typedef void (*gpu_s1_fn) (const uint32_t *, uint64_t, uint64_t, uint64_t,
                           uint32_t *, const uint32_t *,
                           uint32_t, uint32_t, uint32_t,
                           const uint32_t *, const uint32_t *,
                           gpu_s1_const);
typedef void (*gpu_s2_setup_fn) (const uint32_t *, const uint32_t *,
                                 const uint32_t *, uint32_t, uint32_t,
                                 uint32_t, uint32_t, const uint32_t *,
                                 uint32_t, uint32_t *, uint32_t *,
                                 uint32_t, uint32_t, uint32_t,
                                 const uint32_t *, const uint32_t *);
typedef void (*gpu_s2_main_fn) (const uint32_t *, uint32_t, uint32_t,
                                const uint32_t *, uint32_t *,
                                const uint32_t *, uint32_t, uint32_t);
typedef void (*gpu_s2_norm_fn) (uint32_t *, uint32_t, uint32_t *,
                                const uint32_t *, uint32_t, uint32_t,
                                uint32_t, uint32_t);

/* Edwards stage 1 (gpu_edw.cu, kernels gpu_edw_kernel.cuh): N, 2N, 4N of
   the solo kernels by value (constant bank, like gpu_s1_const); the
   distributed kernels read N from global memory. */
struct gpu_edw_const {
  uint32_t N[GPU_SOLO_MAX_L];
  uint32_t N2[GPU_SOLO_MAX_L];
  uint32_t N4[GPU_SOLO_MAX_L];
};
typedef void (*gpu_edw_s1_fn) (const uint32_t *, uint32_t, uint32_t *,
                               const uint32_t *, uint32_t, const uint32_t *,
                               uint32_t, uint32_t, gpu_edw_const);
typedef void (*gpu_edw_build_fn) (const uint32_t *, uint32_t *, uint32_t *,
                                  uint32_t *, uint32_t *, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t,
                                  const uint32_t *, const uint32_t *,
                                  uint32_t, uint32_t, gpu_edw_const);
typedef void (*gpu_edw_tree_fn) (int, uint32_t *, uint32_t, uint32_t *,
                                 uint32_t, const uint32_t *, uint32_t,
                                 uint32_t, gpu_edw_const);
typedef void (*gpu_edw_norm_fn) (uint32_t *, uint32_t *, const uint32_t *,
                                 uint32_t, uint32_t, uint32_t,
                                 const uint32_t *, uint32_t, uint32_t,
                                 gpu_edw_const);
struct gpu_edw_fns {
  gpu_edw_s1_fn s1;          /* the op stream */
  gpu_edw_s1_fn sp[2][2];    /* the op stream modulo F = 2^nb - 1 ([0][ws])
                                or 2^nb + 1 ([1][ws]), inputs N | F
                                (gpu_sp.cuh; solo L >= 2 only, NULL with
                                GPU_NO_EDW_SP); ws = (32 L - nb) / 32 */
  gpu_edw_build_fn build;    /* table of odd multiples */
  gpu_edw_tree_fn tree;      /* product tree for the batched inversion */
  gpu_edw_norm_fn norm;      /* affine entries */
};

struct gpu_kernel_set {
  gpu_s1_fn s1;          /* -param 3 (the default) */
  gpu_s1_fn s1_gen;      /* -param 1 and 2: solo and distributed shapes
                            only (NULL for the wide ones) */
  gpu_s2_setup_fn s2_setup;
  gpu_s2_norm_fn s2_norm;
  gpu_s2_main_fn s2_main;
  gpu_edw_fns edw;       /* Edwards stage 1: solo and distributed L >= 2
                            (all NULL with GPU_NO_EDW or for wide shapes) */
};

struct gpu_kernel_table {
  gpu_kernel_set solo[GPU_SOLO_MAX_L + 1];
  gpu_kernel_set dist[GPU_DIST_MAX_L + 1];
  gpu_kernel_set wide[GPU_DIST_MAX_L + 1];   /* stage 2 for L >= 7 only */
};

/* Kernels for TPI threads per curve (1 = solo, up to GPU_WIDE_MAX_TPI) and
   L limbs per thread, or NULL if not compiled.  Above 32 threads per curve
   the stage 2 kernels are NULL for L < 7. */
const gpu_kernel_set *gpu_kernels (uint32_t tpi, uint32_t L);

#endif /* _GPU_KERNELS_H */
