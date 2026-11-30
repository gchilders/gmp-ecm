/* gpu_edw_stub.h: TEMPORARY stand-in for the kernel track's gpu_edw.h
   (same declarations as its draft), until that branch is merged.  The
   functions are implemented on the host with GMP in gpu_edw_stub.c. */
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

#define GPU_EDW_ERR_NOKERNEL -1
#define GPU_EDW_ERR_TOOBIG   -2
#define GPU_EDW_ERR_NOMEM    -3
#define GPU_EDW_ERR_ARG      -4

#ifdef __cplusplus
extern "C" {
#endif

size_t gpu_edw_max_bits (void);
unsigned gpu_edw_default_curves (size_t bits);
int gpu_edw_choose_w (size_t bits, unsigned ncurves, size_t free_mem);
size_t gpu_edw_bytes_per_curve (size_t bits, int w);
uint32_t *gpu_edw_recode (const mpz_t s, int w, size_t *nops,
                          uint64_t *ndbl, uint64_t *nadd);
int gpu_edw_stage1 (mpz_t *X, mpz_t *Y, mpz_t *Z, mpz_t *factors,
                    const mpz_t N, const mpz_t *x0, const mpz_t *y0,
                    const mpz_t *d, unsigned ncurves,
                    const uint32_t *ops, size_t nops, int w, int verbose,
                    float *gputime, float *buildtime);

#ifdef __cplusplus
}
#endif

#endif /* _GPU_EDW_H */
