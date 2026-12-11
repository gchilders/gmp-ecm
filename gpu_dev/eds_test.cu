/* eds_test.cu: check the GPU EDS pieces (gpu_eds.cu) against eds2.c
   (through eds_ref.c), value for value, for several moduli, kernel shapes
   and batches of curves: curve setup, psi_single, progressions (with
   inverses) and the R_k table.  A curve with y = 0 checks the dead-curve
   path.

   gcc -O2 -I<build dir> -I.. -c eds_ref.c
   nvcc -O2 -arch=sm_75 -I.. -I<build dir> \
     -o eds_test eds_test.cu eds_ref.o <build dir>/.libs/libecm.a -lgmp
   ./eds_test [bench] */

#include "../gpu_eds.cu"
#include <gmp.h>
#include <chrono>

extern "C" {
int eds_ref_init (const mpz_t N, const mpz_t x, const mpz_t y, const mpz_t a,
                  mpz_t *cv6);
void eds_ref_psi (int64_t k, mpz_t r);
int eds_ref_prog (int64_t e, int64_t step, size_t L, mpz_t *out, mpz_t *inv,
                  int mode);
int eds_ref_IF (int64_t D, size_t nmax, mpz_t *out);
int eds_ref_shift (int64_t D, mpz_t *T, size_t n1, int64_t v0, int64_t w0,
                   size_t M, mpz_t *out);
}

static gmp_randstate_t rs;
static long failures = 0, checks = 0;

static mpz_t *
zvec (size_t n)
{
  mpz_t *v = (mpz_t *) malloc (n * sizeof (mpz_t));
  for (size_t i = 0; i < n; i++)
    mpz_init (v[i]);
  return v;
}

static void
zfree (mpz_t *v, size_t n)
{
  for (size_t i = 0; i < n; i++)
    mpz_clear (v[i]);
  free (v);
}

static void
cmp (const char *what, int c, size_t i, const mpz_t g, const mpz_t r)
{
  checks++;
  if (mpz_cmp (g, r) != 0)
    {
      if (failures < 20)
        gmp_fprintf (stderr, "MISMATCH %s curve %d item %lu:\n  gpu %Zd\n"
                     "  cpu %Zd\n", what, c, (unsigned long) i, g, r);
      failures++;
    }
}

struct pcase { int64_t e, step; size_t L; int inv; };

static void
run (int bits, int C, uint32_t tpi, uint32_t L, int ydead)
{
  mpz_t N, p, t;
  mpz_inits (N, p, t, NULL);
  mpz_urandomb (p, rs, bits / 2);
  mpz_setbit (p, bits / 2 - 1);
  mpz_nextprime (p, p);
  mpz_urandomb (t, rs, bits - bits / 2);
  mpz_setbit (t, bits - bits / 2 - 1);
  mpz_nextprime (t, t);
  mpz_mul (N, p, t);

  gpu_eds *E = gpu_eds_create (N, C, 0, tpi, L);
  if (E == NULL)
    {
      fprintf (stderr, "%d bits: no kernels\n", bits);
      failures++;
      return;
    }
  printf ("%5d bits, %3d curves, %2u x %u limbs (v %u, p %u, r %u):", bits,
          C, E->tpi, E->L, E->fv.tpi, E->fp.tpi, E->fr.tpi);
  fflush (stdout);
  long f0 = failures;

  mpz_t *x = zvec (C), *y = zvec (C), *a = zvec (C);
  for (int c = 0; c < C; c++)
    {
      mpz_urandomm (x[c], rs, N);
      mpz_urandomm (y[c], rs, N);
      mpz_urandomm (a[c], rs, N);
    }
  if (ydead >= 0)
    mpz_set_ui (y[ydead], 0);
  int nd = gpu_eds_setup (E, x, y, a);
  if (nd != (ydead >= 0) || (ydead >= 0 && !gpu_eds_dead (E, ydead)))
    {
      fprintf (stderr, "dead curves: %d, expected %d\n", nd, ydead >= 0);
      failures++;
    }

  const int64_t ks[] = { 1, 2, 3, 4, 5, 6, -7, 8, 30030, -30031,
                         (1LL << 40) + 12345, -((1LL << 50) + 999) };
  const int nk = sizeof (ks) / sizeof (ks[0]);
  std::vector<pcase> pc = {
    { 30030, 30030, 5, 1 },          /* short: psi_singles */
    { 7, 30030, 100, 0 },
    { -1001 * 30030 + 15, 30030, 300, 1 },
    { 210, 210, 64, 1 },
    { 1, 2, 2000, 1 },
    { 11, 30030, 4099, 0 },           /* last chain shorter than 4 */
  };
  if (bits <= 2000)                  /* long: many chains per curve */
    pc.push_back ({ 5 * 30030 + 1, 30030, 20000, 1 });
  const size_t nmaxs[] = { 1, 5, 480 };
  size_t Lmax = 0;
  for (const pcase &q : pc)
    Lmax = std::max (Lmax, q.L);

  mpz_t *cv = zvec ((size_t) C * 6), *ref = zvec (6);
  mpz_t *ps = zvec ((size_t) C * nk);
  mpz_t *ro = zvec (Lmax), *ri = zvec (Lmax);
  gpu_eds_get_curve (E, cv);
  gpu_eds_psi (E, ks, nk, ps);
  /* the GPU results first (setup state is per batch), then each curve on
     the CPU */
  std::vector<mpz_t *> po, pi;
  for (const pcase &q : pc)
    {
      mpz_t *o = zvec ((size_t) C * q.L), *i = zvec ((size_t) C * q.L);
      if (gpu_eds_prog (E, q.e, q.step, q.L, o, q.inv ? i : NULL) != 0)
        {
          fprintf (stderr, "gpu_eds_prog failed\n");
          failures++;
        }
      po.push_back (o);
      pi.push_back (i);
    }
  std::vector<mpz_t *> ifs;
  for (size_t nm : nmaxs)
    {
      mpz_t *o = zvec ((size_t) C * nm);
      if (gpu_eds_IF (E, 30030, nm, o) != 0)
        {
          fprintf (stderr, "gpu_eds_IF failed\n");
          failures++;
        }
      ifs.push_back (o);
    }

  for (int c = 0; c < C; c++)
    {
      int r = eds_ref_init (N, x[c], y[c], a[c], ref);
      if (c == ydead)
        {
          if (r == 0)
            {
              fprintf (stderr, "cpu: y = 0 curve not refused\n");
              failures++;
            }
          continue;
        }
      for (int i = 0; i < 6; i++)
        cmp ("setup", c, i, cv[c * 6 + i], ref[i]);
      for (int j = 0; j < nk; j++)
        {
          eds_ref_psi (ks[j], t);
          cmp ("psi", c, j, ps[c * nk + j], t);
        }
      for (size_t qi = 0; qi < pc.size (); qi++)
        {
          const pcase &q = pc[qi];
          int mode = (c + (int) qi) & 1;     /* chains or projective */
          if (eds_ref_prog (q.e, q.step, q.L, ro, q.inv ? ri : NULL, mode))
            {
              fprintf (stderr, "cpu prog failed\n");
              failures++;
              continue;
            }
          for (size_t j = 0; j < q.L; j++)
            {
              cmp ("prog", c, j, po[qi][c * q.L + j], ro[j]);
              if (q.inv)
                cmp ("prog inverse", c, j, pi[qi][c * q.L + j], ri[j]);
            }
        }
      for (size_t ni = 0; ni < sizeof (nmaxs) / sizeof (nmaxs[0]); ni++)
        {
          size_t nm = nmaxs[ni];
          if (eds_ref_IF (30030, nm, ro))
            {
              fprintf (stderr, "cpu IF failed\n");
              failures++;
              continue;
            }
          for (size_t k = 0; k < nm; k++)
            cmp ("IF", c, k, ifs[ni][c * nm + k], ro[k]);
        }
    }
  printf (" %s\n", failures == f0 ? "ok" : "FAILED");

  for (size_t qi = 0; qi < po.size (); qi++)
    {
      zfree (po[qi], (size_t) C * pc[qi].L);
      zfree (pi[qi], (size_t) C * pc[qi].L);
    }
  for (size_t ni = 0; ni < ifs.size (); ni++)
    zfree (ifs[ni], (size_t) C * nmaxs[ni]);
  zfree (cv, (size_t) C * 6);
  zfree (ref, 6);
  zfree (ps, (size_t) C * nk);
  zfree (ro, Lmax);
  zfree (ri, Lmax);
  zfree (x, C);
  zfree (y, C);
  zfree (a, C);
  gpu_eds_destroy (E);
  mpz_clears (N, p, t, NULL);
}

struct scase { int64_t D; size_t n1; int64_t v0, w0; size_t M; const char *what; };

/* eds2.c's shift against the GPU's, on random T for C curves */
static void
run_shift (int bits, int C)
{
  mpz_t N, p, t;
  mpz_inits (N, p, t, NULL);
  mpz_urandomb (p, rs, bits / 2);
  mpz_setbit (p, bits / 2 - 1);
  mpz_nextprime (p, p);
  mpz_urandomb (t, rs, bits - bits / 2);
  mpz_setbit (t, bits - bits / 2 - 1);
  mpz_nextprime (t, t);
  mpz_mul (N, p, t);
  gpu_eds *E = gpu_eds_create (N, C, 0);
  printf ("%5d bits, %3d curves, shift (v %u, p %u, r %u):", bits, C,
          E->fv.tpi, E->fp.tpi, E->fr.tpi);
  fflush (stdout);
  long f0 = failures;
  mpz_t *x = zvec (C), *y = zvec (C), *a = zvec (C), *ref = zvec (6);
  for (int c = 0; c < C; c++)
    {
      mpz_urandomm (x[c], rs, N);
      mpz_urandomm (y[c], rs, N);
      mpz_urandomm (a[c], rs, N);
    }
  gpu_eds_setup (E, x, y, a);
  const int64_t h = 15015, k0 = -239;        /* D = 30030, n1 = 480 */
  const scase sc[] = {
    /* home window -> the next window (c = -D n1: one sequence) */
    { 30030, 480, (2 * k0 + 1) * h, (2 * (k0 + 480) + 1) * h, 1000, "home" },
    /* a build step: targets off the grid by a summand */
    { 30030, 480, (2 * k0 + 1) * h, (2 * (k0 - 300) + 1) * h - 2002, 1100,
      "build" },
    /* c not a multiple of D: two sequences */
    { 30030, 100, 12345, 12345 + 7 * 30030 + 11, 300, "two seq" },
    /* M < n1 */
    { 2310, 480, 1155 * (2 * k0 + 1), 1155 * (2 * k0 + 1) - 4, 50, "short" },
  };
  for (const scase &q : sc)
    {
      mpz_t *T = zvec ((size_t) C * q.n1), *go = zvec ((size_t) C * q.M);
      mpz_t *ro = zvec (q.M);
      for (size_t i = 0; i < (size_t) C * q.n1; i++)
        mpz_urandomm (T[i], rs, N);
      int gr = gpu_eds_shift (E, q.D, T, q.n1, q.v0, q.w0, q.M, go);
      for (int c = 0; c < C && gr == 0; c++)
        {
          eds_ref_init (N, x[c], y[c], a[c], ref);
          if (eds_ref_shift (q.D, T + (size_t) c * q.n1, q.n1, q.v0, q.w0, q.M,
                             ro))
            {
              fprintf (stderr, "cpu shift failed (%s)\n", q.what);
              failures++;
              break;
            }
          for (size_t i = 0; i < q.M; i++)
            cmp (q.what, c, i, go[(size_t) c * q.M + i], ro[i]);
        }
      if (gr != 0)
        {
          fprintf (stderr, "gpu shift failed (%s)\n", q.what);
          failures++;
        }
      zfree (T, (size_t) C * q.n1);
      zfree (go, (size_t) C * q.M);
      zfree (ro, q.M);
    }
  printf (" %s\n", failures == f0 ? "ok" : "FAILED");
  zfree (x, C);
  zfree (y, C);
  zfree (a, C);
  zfree (ref, 6);
  gpu_eds_destroy (E);
  mpz_clears (N, p, t, NULL);
}

/* throughput of the pieces at BITS for C curves: psi_single and the
   progression recurrence (mulmods per second, all curves) */
static void
bench (int bits, int C, const char *shape = NULL)
{
  if (shape != NULL)
    setenv ("GMPECM_EDS_SHAPE", shape, 1);
  else
    unsetenv ("GMPECM_EDS_SHAPE");
  mpz_t N;
  mpz_init (N);
  mpz_urandomb (N, rs, bits);
  mpz_setbit (N, bits - 1);
  mpz_nextprime (N, N);
  gpu_eds *E = gpu_eds_create (N, C, 0);
  mpz_t *x = zvec (C), *y = zvec (C), *a = zvec (C);
  for (int c = 0; c < C; c++)
    {
      mpz_urandomm (x[c], rs, N);
      mpz_urandomm (y[c], rs, N);
      mpz_urandomm (a[c], rs, N);
    }
  gpu_eds_setup (E, x, y, a);
  const int nk = 64;
  std::vector<int64_t> ks (nk);
  for (int j = 0; j < nk; j++)
    ks[j] = (1LL << 40) + 7 * j;
  uint32_t *o = ed_alloc (E, (size_t) C * nk);
  ed_psi (E, ks, ed_o (o, nk, 1));
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  auto t0 = std::chrono::steady_clock::now ();
  ed_psi (E, ks, ed_o (o, nk, 1));
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  double s = std::chrono::duration<double> (
      std::chrono::steady_clock::now () - t0).count ();
  /* 40 doublings of 6 squarings + 4 x 5 + 4 x 4 products */
  double mm = (double) C * nk * 40 * (6 + 36);
  printf ("%5d bits, %d curves (%u x %u): psi_single %.2f ms per curve "
          "per call (%.3g mulmod/s)", bits, C, E->tpi, E->L,
          s * 1e3 / ((double) C * nk), mm / s);
  CUDA_CHECK (cudaFree (o));
  /* out, den and the inversion: about 3 GB */
  size_t L = (size_t) (1e9 / ((double) C * E->n * 4));
  if (L > 20000)
    L = 20000;
  o = ed_alloc (E, (size_t) C * L);
  ed_prog (E, o, L, NULL, 0, 30030, 30030, L);
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  t0 = std::chrono::steady_clock::now ();
  ed_prog (E, o, L, NULL, 0, 30030 * 3, 30030, L);
  CUDA_CHECK (cudaStreamSynchronize (E->st));
  s = std::chrono::duration<double> (
      std::chrono::steady_clock::now () - t0).count ();
  printf (", progression %.1f ns per term per curve\n",
          s * 1e9 / ((double) C * L));
  CUDA_CHECK (cudaFree (o));
  zfree (x, C);
  zfree (y, C);
  zfree (a, C);
  gpu_eds_destroy (E);
  mpz_clear (N);
}

/* time of one shift of N1 values to M targets for C curves (D = 30030 or
   DD, random T), per output per curve */
static void
bench_shift (int bits, int C, size_t n1, size_t M, int64_t D)
{
  mpz_t N;
  mpz_init (N);
  mpz_urandomb (N, rs, bits);
  mpz_setbit (N, bits - 1);
  mpz_nextprime (N, N);
  gpu_eds *E = gpu_eds_create (N, C, 0);
  mpz_t *x = zvec (C), *y = zvec (C), *a = zvec (C);
  for (int c = 0; c < C; c++)
    {
      mpz_urandomm (x[c], rs, N);
      mpz_urandomm (y[c], rs, N);
      mpz_urandomm (a[c], rs, N);
    }
  gpu_eds_setup (E, x, y, a);
  const int64_t h = D / 2, k0 = -(int64_t) (n1 / 2) + 1;
  ed_set_IF (E, D, n1);
  uint32_t *T = ed_alloc (E, (size_t) C * n1), *o = ed_alloc (E, (size_t) C * M);
  ed_vop (E, VO_COPY, n1, ed_o (T, n1, 1), ed_o (E->d_IF, E->nIF, 1),
          ed_o (NULL, 0, 0));
  CUDA_CHECK (cudaDeviceSynchronize ());
  for (int rep = 0; rep < 2; rep++)
    {
      auto t0 = std::chrono::steady_clock::now ();
      int r = ed_shift (E, o, M, T, n1, n1, (2 * k0 + 1) * h,
                        (2 * (k0 + (int64_t) n1 + 1000 * rep) + 1) * h, M);
      CUDA_CHECK (cudaDeviceSynchronize ());
      double s = std::chrono::duration<double> (
          std::chrono::steady_clock::now () - t0).count ();
      if (rep == 1)
        printf ("%5d bits, %d curves: shift n1 = %zu -> M = %zu (D = %ld): "
                "%.1f ms, %.3f ms per curve, %.1f ns per output per curve%s\n",
                bits, C, n1, M, (long) D, s * 1e3, s * 1e3 / C,
                s * 1e9 / ((double) C * M), r ? " (FAILED)" : "");
    }
  ed_free (E, T);
  ed_free (E, o);
  zfree (x, C);
  zfree (y, C);
  zfree (a, C);
  gpu_eds_destroy (E);
  mpz_clear (N);
}

int
main (int argc, char **argv)
{
  gmp_randinit_default (rs);
  gmp_randseed_ui (rs, 20261202);
  if (argc > 5 && strcmp (argv[1], "shift") == 0)
    {
      bench_shift (atoi (argv[2]), atoi (argv[3]), atol (argv[4]),
                   atol (argv[5]), argc > 6 ? atol (argv[6]) : 30030);
      return 0;
    }
  if (argc > 3 && strcmp (argv[1], "one") == 0)
    {
      bench (atoi (argv[2]), atoi (argv[3]), argc > 4 ? argv[4] : NULL);
      return 0;
    }
  if (argc > 1 && strcmp (argv[1], "bench") == 0)
    {
      bench (665, 1024);
      bench (665, 4096);
      bench (665, 10240);
      bench (665, 4096, "2:12");
      bench (665, 4096, "4:6");
      bench (665, 4096, "8:3");
      bench (300, 4096);
      bench (300, 4096, "2:5");
      bench (1000, 4096);
      bench (1000, 4096, "8:4");
      bench (2000, 2048);
      bench (2000, 2048, "16:4");
      return 0;
    }
  const int sizes[] = { 120, 300, 665, 1000, 2000, 4000, 8000 };
  for (int b : sizes)
    run (b, 37, 0, 0, b == 665 ? 3 : -1);
  /* other shapes at c200 */
  run (665, 33, 8, 3, -1);
  run (665, 40, 4, 6, 0);
  run (665, 32, 32, 1, -1);
  run (665, 5, 16, 2, -1);
  /* forced chain counts (chains of at least 64 terms) */
  setenv ("GMPECM_EDS_CHAINS", "1", 1);
  run (665, 37, 0, 0, -1);
  setenv ("GMPECM_EDS_CHAINS", "7", 1);
  run (1000, 37, 0, 0, 5);
  unsetenv ("GMPECM_EDS_CHAINS");
  /* the shift: default, blocked transforms (2^11, 2^10), small curve
     batches */
  for (int b : { 300, 665, 1000, 2000 })
    run_shift (b, 16);
  setenv ("GMPECM_EDS_MP_LG", "11", 1);
  run_shift (665, 16);
  setenv ("GMPECM_EDS_MP_LG", "10", 1);
  setenv ("GMPECM_EDS_CONV_MB", "1", 1);
  run_shift (665, 21);
  unsetenv ("GMPECM_EDS_MP_LG");
  unsetenv ("GMPECM_EDS_CONV_MB");
  /* solo and narrow at the same sizes */
  run (300, 37, 2, 5, -1);
  run (665, 37, 1, 24, 7);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures != 0;
}
