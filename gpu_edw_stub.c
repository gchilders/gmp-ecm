/* gpu_edw_stub.c: TEMPORARY host implementation of gpu_edw.h's API with
   the GMP reference of edwards.c, until the kernel track is merged. */
#include "ecm-impl.h"
#include "gpu_edw_stub.h"

size_t
gpu_edw_max_bits (void)
{
  return 1020;
}

unsigned
gpu_edw_default_curves (size_t bits)
{
  (void) bits;
  return 64;
}

int
gpu_edw_choose_w (size_t bits, unsigned ncurves, size_t free_mem)
{
  (void) bits; (void) ncurves; (void) free_mem;
  return 8;
}

size_t
gpu_edw_bytes_per_curve (size_t bits, int w)
{
  return (size_t) 3 << (w - 2) * ((bits + 35) / 32) * 4;
}

uint32_t *
gpu_edw_recode (const mpz_t s, int w, size_t *nops, uint64_t *ndbl,
                uint64_t *nadd)
{
  return edw_ref_recode (s, w, nops, ndbl, nadd);
}

int
gpu_edw_stage1 (mpz_t *X, mpz_t *Y, mpz_t *Z, mpz_t *factors,
                const mpz_t N, const mpz_t *x0, const mpz_t *y0,
                const mpz_t *d, unsigned ncurves, const uint32_t *ops,
                size_t nops, int w, int verbose, float *gputime,
                float *buildtime)
{
  return edw_ref_stage1 (X, Y, Z, factors, N, x0, y0, d, ncurves, ops, nops,
                         w, verbose, gputime, buildtime);
}
