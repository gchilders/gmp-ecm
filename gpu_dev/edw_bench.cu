/* edw_bench.cu: twisted Edwards stage 1 (solo, one thread per curve, L
   limbs) against the production -param 2 / -param 3 Montgomery ladders
   (gpu_stage1_kernel.cuh), same binary, same curve count, back to back.
   The Edwards kernels are the production ones (gpu_edw_kernel.cuh); the
   a = 1 and extended-table variants are instantiated here only.  Report:
   gpu_dev/EDW_PROTOTYPE.md (prototype), PERF_LOG.md entry F-K.

   nvcc -O3 -arch=sm_86 -std=c++17 -I.. -DL_=21 -Xcompiler -fopenmp \
        -o edw_bench_21 edw_bench.cu ../.libs/libecm.a -lgmp -lgomp
   flock bench/.gpu.lock ./edw_bench_21 check 10000 6,8,10,12
   flock bench/.gpu.lock ./edw_bench_21 bench 3000000 6,8,10,12 [ms]
   flock bench/.gpu.lock ./edw_bench_21 api 3000000 12   (production path)

   Curves: a = -1 (-x^2 + y^2 = 1 + d x^2 y^2) and a = 1, random x, y mod
   N, d solved from them.  Scalar: s = compute_s (B1) of libecm (the batch
   product the GPU stage 1 uses), recoded once on the host into a width-w
   NAF (digits odd, |d| < 2^(w-1), at least w - 1 zeros between nonzero
   digits) shared by all curves; table of the 2^(w-2) odd multiples P, 3P,
   .. built on the GPU per curve, curve-interleaved in global memory, in
   the form that makes the addition cheapest:
     a = -1 extended: (Y-X, Y+X, 2dT, 2Z)   affine: (y-x, y+x, 2dxy)
     a = 1  extended: (X, Y, dT, Z)         affine: (x, y, dxy)
   (affine: the GPU builds the points, the host normalises them by a
   batched inversion here; production does it on the GPU, gpu_edw.cu).
   Value bounds: gpu_dev/edw_bounds.py.  The prototype's diagnostic
   switches (EDW_PREFETCH, EDW_TABTEST, EDW_TPB, EDW_SYNC) are gone with
   its private copy of the kernels (git 1426fea has them); -DGPU_EDW_MINB=k
   sets the register cap.

   Env: ONLY=1 (only the production a = -1 affine kernel),
   CURVES (count; default = the -param 2 kernel's full-GPU count),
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
#include "gpu_edw_kernel.cuh"
#include "gpu_edw.h"

#ifndef L_
#define L_ 21
#endif

extern "C" void __ecm_compute_s (mpz_t, unsigned long, int *);
extern "C" int select_and_init_GPU (int, unsigned int *, int);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf (stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString (e_)); exit (1); } } while (0)

#define OP_NOADD GPU_EDW_OP_NOADD
#define OP_NEG GPU_EDW_OP_NEG
#define OP_IDX GPU_EDW_OP_IDX

typedef gm_group G;

/* in-register product / squaring rate (the multiply roofline): 2 per
   iteration, numbers < 2N stay < 2N */
template<int L, bool SQR>
__global__ void __launch_bounds__ (GPU_TPB)
edw_mulrate (uint32_t *d, uint32_t iters, uint32_t nc, uint32_t np0,
             const gpu_edw_const kc)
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

typedef gpu_edw_s1_fn stage1_fn;
typedef gpu_edw_build_fn build_fn;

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
    { edw_stage1_kernel<L_, true, -1, false>, edw_stage1_kernel<L_, true, -1, true> },
    { edw_stage1_kernel<L_, true, 1, false>, edw_stage1_kernel<L_, true, 1, true> } };
  build_fn bfn[2][2] = {
    { edw_build_kernel<L_, true, -1, true, false>, edw_build_kernel<L_, true, -1, false, true> },
    { edw_build_kernel<L_, true, 1, true, false>, edw_build_kernel<L_, true, 1, false, true> } };
  const char *ename[2][2] = { { "edw a=-1 ext", "edw a=-1 aff" },
                              { "edw a=+1 ext", "edw a=+1 aff" } };
  kinfo ("param2 ladder", (const void *) p2fn);
  kinfo ("param3 ladder", (const void *) p3fn);
  for (int ai = 0; ai < 2; ai++)
    for (int f = 0; f < 2; f++)
      kinfo (ename[ai][f], (const void *) efn[ai][f]);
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
          "edw kernel: %d blocks/SM\n", L, nc, blocks, sms, GPU_TPB,
          gpu_edw_minb<L_, true>::value);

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
  gpu_edw_const kc;
  memset (&kc, 0, sizeof (kc));
  gpu_to_limbs (kc.N, L, N);
  mpz_mul_2exp (t, N, 1); gpu_to_limbs (kc.N2, L, t);
  mpz_mul_2exp (t, N, 2); gpu_to_limbs (kc.N4, L, t);
  uint32_t hone[2 * L_];
  gpu_to_limbs (hone, L, N);
  gpu_to_limbs (hone + L, L, Rm);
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
  CK (cudaMalloc (&gscr, (size_t) 9 * L * nc * 4));
  CK (cudaMalloc (&gstate, (size_t) 3 * L * nc * 4));
  CK (cudaMalloc (&gdata, (size_t) 4 * L * nc * 4));
  CK (cudaMalloc (&gdd, (size_t) L * nc * 4));
  CK (cudaMalloc (&gN, 2 * L * 4));   /* N, then R mod N */
  CK (cudaMemcpy (gN, hone, 2 * L * 4, cudaMemcpyHostToDevice));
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
        fn<<<nc / GPU_TPB, GPU_TPB>>> (gops + o, (uint32_t) (e - o),
                                       gstate, gtab, nc, gN, np0, 1, kc);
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
    bfn[ai][aff]<<<gblocks, GPU_TPB>>> (gpts, gtab, gscr, gstate, NULL, 0,
                                        nent, nent, top, nc, gN, gN + L, np0,
                                        1, kc);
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

  /* "api": the production path (gpu_edw_stage1, table build and GPU
     normalisation included) on a prefix of s(B1) with >= tbits doublings,
     at its own default curve count and window, 3 runs alternating with the
     ladders; per curve-bit, and totals for B1 = 3e6 / 110e6 (bits of s:
     4.33e6 / 1.59e8) with the build added once */
  if (strcmp (argv[1], "api") == 0)
    {
      unsigned dummy = 0;
      select_and_init_GPU (-1, &dummy, 0);
      /* the benchmark's own tables would take the API's memory */
      CK (cudaFree (gtab));
      CK (cudaFree (gscr));
      CK (cudaFree (gpts));
      char shape[32];
      snprintf (shape, sizeof shape, "1:%d", L);
      setenv ("GMPECM_EDW_KERNEL", shape, 1);
      const size_t bits = mpz_sizeinbase (N, 2);
      const unsigned enc = getenv ("ECURVES") ? atoi (getenv ("ECURVES"))
                                              : gpu_edw_default_curves (bits);
      const int ew = getenv ("EW") ? atoi (getenv ("EW"))
                                   : gpu_edw_choose_w (bits, enc, 0);
      size_t nops;
      uint32_t *ops = gpu_edw_recode (s, ew, &nops, NULL, NULL);
      size_t o1 = 1;
      uint64_t nd = 0;
      while (o1 < nops && nd < tbits)
        nd += ops[o1++] >> GPU_EDW_OP_SHIFT;
      std::vector<__mpz_struct> cx (enc), cy (enc), cd (enc), cX (enc),
        cY (enc), cZ (enc), cf (enc);
      for (unsigned i = 0; i < enc; i++)
        {
          mpz_inits (&cx[i], &cy[i], &cd[i], &cX[i], &cY[i], &cZ[i], &cf[i],
                     NULL);
          do
            {
              mpz_urandomm (&cx[i], rs, N);
              mpz_urandomm (&cy[i], rs, N);
              mpz_mul (t, &cx[i], &cx[i]); mpz_mul (u, &cy[i], &cy[i]);
              mpz_mul (&cd[i], t, u); mpz_mod (&cd[i], &cd[i], N);
              mpz_sub (u, u, t); mpz_sub_ui (u, u, 1);
            }
          while (!mpz_invert (&cd[i], &cd[i], N));
          mpz_mul (&cd[i], &cd[i], u); mpz_mod (&cd[i], &cd[i], N);
        }
#define MZ(v) ((mpz_t *) (v).data ())
      std::vector<double> te, tb, tp2, tp3;
      for (int rep = 0; rep < 3; rep++)
        {
          tp2.push_back (time_ladder (2, tbits));
          float ms, bms;
          int r = gpu_edw_stage1 (MZ (cX), MZ (cY), MZ (cZ), MZ (cf), N,
                                  MZ (cx), MZ (cy), MZ (cd), enc, ops, o1, ew,
                                  0, &ms, &bms);
          if (r < 0)
            {
              printf ("gpu_edw_stage1 returned %d\n", r);
              return 1;
            }
          te.push_back ((ms - bms) * 1e6 / ((double) nd * enc));
          tb.push_back (bms * 1e6 / enc);
          tp3.push_back (time_ladder (3, tbits));
        }
      const double e = median3 (te), b = median3 (tb), p2 = median3 (tp2),
        p3 = median3 (tp3);
      const double bits3 = 4.33e6, bits110 = 1.59e8;
      printf ("API L=%d curves %u (ladders %u) w=%d %lu dbl: edw %.4f ns/curve-bit,"
              " build %.0f ns/curve; p2 %.4f p3 %.4f; per-bit vs p2 %.4f vs p3"
              " %.4f; B1=3e6 vs p2 %.4f vs p3 %.4f; B1=110e6 vs p2 %.4f vs p3"
              " %.4f\n", L, enc, nc, ew, (unsigned long) nd, e, b, p2, p3,
              e / p2, e / p3, (e * bits3 + b) / (p2 * bits3),
              (e * bits3 + b) / (p3 * bits3), (e * bits110 + b) / (p2 * bits110),
              (e * bits110 + b) / (p3 * bits110));
      free (ops);
      return 0;
    }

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
            /* ONLY=1: the production kernel (a = -1, affine table) only */
            if (getenv ("ONLY") && atoi (getenv ("ONLY")) && (ai || !aff))
              continue;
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
            /* PROF=dbl|alt|add|real: run that stream once (for ncu) */
            if (getenv ("PROF"))
              {
                const std::string pm = getenv ("PROF");
                stream sp;
                uint32_t nent = 1u << (w - 2), rr = 12345;
                if (pm == "real")
                  sp = st;
                else
                  for (uint64_t b = 0; b < tbits / 2; b++)
                    {
                      rr = rr * 1103515245u + 12345u;
                      sp.dbl_before.push_back (pm == "add" ? b * 8 : b);
                      uint32_t op = (pm == "add" ? 0 : (1u << 16))
                                    | ((rr >> 16) % nent)
                                    | ((rr >> 8) & 1 ? OP_NEG : 0);
                      if (pm == "dbl")
                        op = (1u << 16) | OP_NOADD;
                      sp.ops.push_back (op);
                    }
                if (pm != "real")
                  sp.dbl_before.push_back (pm == "add" ? sp.ops.size () * 8
                                                       : sp.ops.size ());
                size_t o1 = 0;
                while (o1 < sp.ops.size () && sp.dbl_before[o1] < tbits)
                  o1++;
                upload_ops (sp);
                double ms = run_ops (efn[ai][aff], aff, sp, 0, o1);
                printf ("PROF %s: %zu ops, %.1f ms\n", pm.c_str (), o1, ms);
                upload_ops (st);
                continue;
              }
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
