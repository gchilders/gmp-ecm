/* edw_test.cu: correctness of the production Edwards stage 1 (gpu_edw.h)
   against a host GMP scalar multiplication.

   nvcc -O3 -arch=sm_86 -std=c++17 -I.. -Xcompiler -fopenmp \
        -o edw_test edw_test.cu ../.libs/libecm.a -lgmp -lgomp
   flock bench/.gpu.lock ./edw_test [quick]
   flock bench/.gpu.lock ./edw_test planner BITS...   (the planned shape only;
                                       EDW_VERBOSE=1 prints the timings)

   Every case: random N (a product of two random primes) of the
   size of a shape (forced with GMPECM_EDW_KERNEL=TPI:L), random curves
   -x^2 + y^2 = 1 + d x^2 y^2 (x, y random, d solved), a scalar, a window;
   the GPU's (X : Y : Z) of a few curves must equal the host's [s] P
   projectively.  The host side uses the unified projective addition
   add-2007-bl (11M), which shares nothing with the GPU's formulas.
   Cases: solo L 2..32, distributed shapes, w 2..12, s = compute_s (B1),
   tiny and edge scalars (1, 2, 3, powers of 2, a 70001-bit power of 2 + 1:
   doubling runs above 65535), the factor-in-inversion path (N = p q, one
   curve whose entry 3P = P + 2P hits the exceptional case of the addition
   law mod p, so its table has Z = 0 mod p; the other curves must stay
   right), sub-batches
   (GMPECM_EDW_MEM), the window choice and the recoding. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <gmp.h>
#include <omp.h>
#include <cuda_runtime.h>
#include "gpu_edw.h"

extern "C" void __ecm_compute_s (mpz_t, unsigned long, int *);
extern "C" int select_and_init_GPU (int, unsigned int *, int);
extern "C" void __ecm_set_verbose (int);
extern "C" FILE *__ecm_stdout, *__ecm_stderr;   /* libecm's output streams */
static int verb = 0;   /* EDW_VERBOSE=1: the API's -v output */

static gmp_randstate_t rs;
static int fails = 0, cases = 0;

/* unified projective addition on a x^2 + y^2 = 1 + d x^2 y^2, a = -1 */
struct pt { mpz_t X, Y, Z; };
static void
padd (pt &r, const pt &p, const pt &q, const mpz_t d, const mpz_t N)
{
  mpz_t A, B, C, D, E, F, G, t, u;
  mpz_inits (A, B, C, D, E, F, G, t, u, NULL);
  mpz_mul (A, p.Z, q.Z); mpz_mod (A, A, N);
  mpz_mul (B, A, A); mpz_mod (B, B, N);
  mpz_mul (C, p.X, q.X); mpz_mod (C, C, N);
  mpz_mul (D, p.Y, q.Y); mpz_mod (D, D, N);
  mpz_mul (E, C, D); mpz_mul (E, E, d); mpz_mod (E, E, N);
  mpz_sub (F, B, E);
  mpz_add (G, B, E);
  mpz_add (t, p.X, p.Y); mpz_add (u, q.X, q.Y); mpz_mul (t, t, u);
  mpz_sub (t, t, C); mpz_sub (t, t, D); mpz_mod (t, t, N);
  mpz_mul (t, t, F); mpz_mul (t, t, A); mpz_mod (r.X, t, N);
  mpz_add (u, D, C);                       /* D - a C, a = -1 */
  mpz_mul (u, u, G); mpz_mul (u, u, A); mpz_mod (r.Y, u, N);
  mpz_mul (t, F, G); mpz_mod (r.Z, t, N);
  mpz_clears (A, B, C, D, E, F, G, t, u, NULL);
}
static void
pmul (pt &r, const mpz_t x, const mpz_t y, const mpz_t d, const mpz_t s,
      const mpz_t N)
{
  pt P, Q;
  mpz_inits (P.X, P.Y, P.Z, Q.X, Q.Y, Q.Z, NULL);
  mpz_set (P.X, x); mpz_set (P.Y, y); mpz_set_ui (P.Z, 1);
  mpz_set (Q.X, x); mpz_set (Q.Y, y); mpz_set_ui (Q.Z, 1);
  for (long b = (long) mpz_sizeinbase (s, 2) - 2; b >= 0; b--)
    {
      padd (Q, Q, Q, d, N);
      if (mpz_tstbit (s, b))
        padd (Q, Q, P, d, N);
    }
  mpz_set (r.X, Q.X); mpz_set (r.Y, Q.Y); mpz_set (r.Z, Q.Z);
  mpz_clears (P.X, P.Y, P.Z, Q.X, Q.Y, Q.Z, NULL);
}

/* (X1 : Y1 : Z1) == (X2 : Y2 : Z2) mod N, and canonical */
static bool
same (const mpz_t X1, const mpz_t Y1, const mpz_t Z1, const pt &r,
      const mpz_t N)
{
  if (mpz_cmp (X1, N) >= 0 || mpz_cmp (Y1, N) >= 0 || mpz_cmp (Z1, N) >= 0
      || mpz_sgn (X1) < 0 || mpz_sgn (Y1) < 0 || mpz_sgn (Z1) < 0)
    return false;
  mpz_t a, b;
  mpz_inits (a, b, NULL);
  bool ok = true;
  mpz_mul (a, X1, r.Z); mpz_mul (b, r.X, Z1); mpz_sub (a, a, b);
  ok = ok && mpz_divisible_p (a, N);
  mpz_mul (a, Y1, r.Z); mpz_mul (b, r.Y, Z1); mpz_sub (a, a, b);
  ok = ok && mpz_divisible_p (a, N);
  ok = ok && mpz_sgn (Z1) != 0;
  mpz_clears (a, b, NULL);
  return ok;
}

static void
rand_prime (mpz_t p, unsigned bits)
{
  mpz_urandomb (p, rs, bits);
  mpz_setbit (p, bits - 1);
  mpz_nextprime (p, p);
}

/* random curve point mod N: x, y random, d = (y^2 - x^2 - 1) / (x^2 y^2) */
static void
rand_curve (mpz_t x, mpz_t y, mpz_t d, const mpz_t N)
{
  mpz_t t, u;
  mpz_inits (t, u, NULL);
  do
    {
      mpz_urandomm (x, rs, N);
      mpz_urandomm (y, rs, N);
      mpz_mul (t, x, x); mpz_mul (u, y, y);
      mpz_mul (d, t, u); mpz_mod (d, d, N);
      mpz_sub (u, u, t); mpz_sub_ui (u, u, 1);
    }
  while (!mpz_invert (d, d, N));
  mpz_mul (d, d, u); mpz_mod (d, d, N);
  mpz_clears (t, u, NULL);
}

/* one case: N, nc curves, scalar s, window w; check the curves in CHK
   (and every curve's factor field); BAD: index of a planted order-4 curve
   mod P (or -1) */
static void
run_case (const char *name, const mpz_t N, unsigned nc, const mpz_t s, int w,
          int bad = -1, const mpz_t P = NULL, unsigned nchk = 4)
{
  cases++;
  std::vector<__mpz_struct> x (nc), y (nc), d (nc), X (nc), Y (nc), Z (nc),
    f (nc);
  for (unsigned i = 0; i < nc; i++)
    {
      mpz_inits (&x[i], &y[i], &d[i], &X[i], &Y[i], &Z[i], &f[i], NULL);
      rand_curve (&x[i], &y[i], &d[i], N);
    }
  mpz_t q, im, t;
  mpz_inits (q, im, t, NULL);
  if (bad >= 0)
    {
      /* mod p (p = 3 mod 4): a point P = (x, y) whose table entry 3P
         = P + 2P meets the exceptional case of the addition law,
         d x1 y1 x2 y2 = 1 with (x2, y2) = 2P: then Z(3P) = (D - C)(D + C)
         = 0 mod p.  With A = x^2, B = y^2 and d from the curve equation
         this is 3 B^2 - (2A + 4) B - A^2 = 0: take x at random until B
         and y = sqrt (B) exist.  Mod q the random point of curve BAD. */
      mpz_divexact (q, N, P);
      mpz_t xa, A_, B_, disc, sq, e4, dp, x2, y2, num, den;
      mpz_inits (xa, A_, B_, disc, sq, e4, dp, x2, y2, num, den, NULL);
      mpz_add_ui (e4, P, 1);
      mpz_divexact_ui (e4, e4, 4);                 /* sqrt = a^((p+1)/4) */
      for (;;)
        {
          mpz_urandomm (xa, rs, P);
          mpz_mul (A_, xa, xa); mpz_mod (A_, A_, P);
          mpz_mul_ui (t, A_, 2); mpz_add_ui (t, t, 4);   /* 2A + 4 */
          mpz_mul (disc, t, t);
          mpz_mul (sq, A_, A_); mpz_addmul_ui (disc, sq, 12);
          mpz_mod (disc, disc, P);
          if (mpz_jacobi (disc, P) != 1)
            continue;
          mpz_powm (sq, disc, e4, P);
          mpz_add (B_, t, sq);
          mpz_set_ui (num, 6);
          mpz_invert (num, num, P);
          mpz_mul (B_, B_, num); mpz_mod (B_, B_, P);
          if (mpz_jacobi (B_, P) != 1)
            continue;
          mpz_powm (im, B_, e4, P);                    /* y */
          /* d = (B - A - 1) / (A B) */
          mpz_sub (dp, B_, A_); mpz_sub_ui (dp, dp, 1);
          mpz_mul (den, A_, B_);
          if (!mpz_invert (den, den, P))
            continue;
          mpz_mul (dp, dp, den); mpz_mod (dp, dp, P);
          /* check: 2P = (2xy / (B - A), (B + A) / (2 + A - B)), d x y x2 y2 = 1 */
          mpz_sub (den, B_, A_);
          if (!mpz_invert (den, den, P))
            continue;
          mpz_mul (x2, xa, im); mpz_mul_2exp (x2, x2, 1); mpz_mul (x2, x2, den);
          mpz_mod (x2, x2, P);
          mpz_add_ui (den, A_, 2); mpz_sub (den, den, B_);
          if (!mpz_invert (den, den, P))
            continue;
          mpz_add (y2, B_, A_); mpz_mul (y2, y2, den); mpz_mod (y2, y2, P);
          mpz_mul (t, dp, xa); mpz_mul (t, t, im); mpz_mul (t, t, x2);
          mpz_mul (t, t, y2); mpz_mod (t, t, P);
          if (mpz_cmp_ui (t, 1) == 0)
            break;
        }
      /* CRT of (x, y, d) mod p and mod q */
      mpz_t pinv, qinv;
      mpz_inits (pinv, qinv, NULL);
      mpz_invert (qinv, q, P);   /* q^-1 mod p */
      mpz_invert (pinv, P, q);   /* p^-1 mod q */
      auto crt = [&] (mpz_t r, const mpz_t ap, const mpz_t aq) {
        mpz_t u, v;
        mpz_inits (u, v, NULL);
        mpz_mul (u, ap, qinv); mpz_mul (u, u, q);
        mpz_mul (v, aq, pinv); mpz_mul (v, v, P);
        mpz_add (r, u, v); mpz_mod (r, r, N);
        mpz_clears (u, v, NULL);
      };
      mpz_t xq, yq, dq;
      mpz_inits (xq, yq, dq, NULL);
      mpz_mod (xq, &x[bad], q);
      mpz_mod (yq, &y[bad], q);
      mpz_mod (dq, &d[bad], q);
      crt (&x[bad], xa, xq);
      crt (&y[bad], im, yq);
      crt (&d[bad], dp, dq);
      mpz_clears (xq, yq, dq, pinv, qinv, NULL);
      mpz_clears (xa, A_, B_, disc, sq, e4, dp, x2, y2, num, den, NULL);
    }
  size_t nops;
  uint64_t ndbl, nadd;
  uint32_t *ops = gpu_edw_recode (s, w, &nops, &ndbl, &nadd);
  if (ops == NULL)
    {
      printf ("FAIL %s: recode returned NULL\n", name);
      fails++;
      return;
    }
  float ms = 0, bms = 0;
#define MZ(v) ((mpz_t *) (v).data ())
  int r = gpu_edw_stage1 (MZ (X), MZ (Y), MZ (Z), MZ (f), N,
                          MZ (x), MZ (y), MZ (d), nc, ops, nops, w,
                          verb, &ms, &bms);
  free (ops);
  int bad_cnt = 0;
  std::vector<unsigned> chk;
  for (unsigned k = 0; k < nchk && k < nc; k++)
    chk.push_back ((unsigned) ((uint64_t) k * (nc - 1) / (nchk > 1 ? nchk - 1 : 1)));
  if (bad >= 0)
    {
      chk.push_back (bad);
      if (bad + 1 < (int) nc)
        chk.push_back (bad + 1);
    }
  int expect_r = bad >= 0 ? 1 : 0;
  if (r != expect_r)
    {
      printf ("FAIL %s: return %d, expected %d\n", name, r, expect_r);
      bad_cnt++;
    }
  for (unsigned i = 0; i < nc; i++)
    if ((int) i != bad && mpz_sgn (&f[i]) != 0)
      {
        printf ("FAIL %s: curve %u has a factor %s\n", name, i,
                mpz_get_str (NULL, 10, &f[i]));
        bad_cnt++;
      }
  std::vector<int> okv (chk.size (), 1);
#pragma omp parallel for schedule (dynamic)
  for (size_t k = 0; k < chk.size (); k++)
    {
      unsigned i = chk[k];
      if ((int) i == bad)
        {
          okv[k] = mpz_sgn (&f[i]) != 0 && mpz_divisible_p (&f[i], P)
                   && mpz_sgn (&Z[i]) == 0;
          continue;
        }
      pt rr;
      mpz_inits (rr.X, rr.Y, rr.Z, NULL);
      pmul (rr, &x[i], &y[i], &d[i], s, N);
      okv[k] = same (&X[i], &Y[i], &Z[i], rr, N);
      mpz_clears (rr.X, rr.Y, rr.Z, NULL);
    }
  for (size_t k = 0; k < chk.size (); k++)
    if (!okv[k])
      {
        printf ("FAIL %s: curve %u differs from GMP%s\n", name, chk[k],
                (int) chk[k] == bad ? " (planted factor curve)" : "");
        bad_cnt++;
      }
  printf ("%s %s: %u curves, s %zu bits, w=%d, %lu dbl %lu add, %zu checked,"
          " %.1f ms (build %.1f)\n", bad_cnt ? "FAIL" : "ok  ", name, nc,
          mpz_sizeinbase (s, 2), w, (unsigned long) ndbl, (unsigned long) nadd,
          chk.size (), ms, bms);
  fflush (stdout);
  if (bad_cnt)
    fails++;
  for (unsigned i = 0; i < nc; i++)
    mpz_clears (&x[i], &y[i], &d[i], &X[i], &Y[i], &Z[i], &f[i], NULL);
  mpz_clears (q, im, t, NULL);
}

/* N of exactly the size of shape (tpi, L): two primes, bits 32 n - 4 */
static void
make_N (mpz_t N, unsigned n, mpz_t p = NULL, bool p3mod4 = false)
{
  unsigned bits = 32 * n - 4;
  mpz_t a, b;
  mpz_inits (a, b, NULL);
  do
    {
      do
        rand_prime (a, bits / 2);
      while (p3mod4 && mpz_fdiv_ui (a, 4) != 3);
      rand_prime (b, bits - bits / 2);
      mpz_mul (N, a, b);
    }
  while (mpz_sizeinbase (N, 2) != bits);
  if (p != NULL)
    mpz_set (p, a);
  mpz_clears (a, b, NULL);
}

static void
setshape (unsigned tpi, unsigned L)
{
  char buf[32];
  snprintf (buf, sizeof buf, "%u:%u", tpi, L);
  setenv ("GMPECM_EDW_KERNEL", buf, 1);
}

int
main (int argc, char **argv)
{
  const bool quick = argc > 1 && strcmp (argv[1], "quick") == 0;
  if (getenv ("EDW_VERBOSE"))
    {
      verb = 2;   /* OUTPUT_VERBOSE */
      __ecm_stdout = stdout;
      __ecm_stderr = stderr;
      __ecm_set_verbose (2);
    }
  /* "planner BITS...": only the planner's own choice at these sizes */
  const bool only_planner = argc > 1 && strcmp (argv[1], "planner") == 0;
  unsigned dummy = 0;
  if (select_and_init_GPU (-1, &dummy, 0) != 0)
    return 1;
  gmp_randinit_default (rs);
  gmp_randseed_ui (rs, 20261130);
  printf ("gpu_edw_max_bits %zu\n", gpu_edw_max_bits ());
  mpz_t N, s, p;
  mpz_inits (N, s, p, NULL);
  char name[128];
  auto planner_case = [&] (unsigned bits) {
    if (bits > gpu_edw_max_bits ())
      {
        printf ("skip planner %u bits (not in this build)\n", bits);
        return;
      }
    mpz_t a;
    mpz_init (a);
    do
      {
        rand_prime (p, bits / 2);
        rand_prime (a, bits - bits / 2);
        mpz_mul (N, p, a);
      }
    while (mpz_sizeinbase (N, 2) != bits);
    mpz_clear (a);
    unsigned nc = gpu_edw_default_curves (bits);
    int w = gpu_edw_choose_w (bits, nc, 0);
    snprintf (name, sizeof name, "planner %u bits (default %u curves)",
              bits, nc);
    mpz_t sm;
    mpz_init (sm);
    __ecm_compute_s (sm, getenv ("EDW_B1") ? atol (getenv ("EDW_B1"))
                         : bits > 8000 ? 30 : bits > 1020 ? 200 : 1000, NULL);
    run_case (name, N, nc, sm, w, -1, NULL, bits > 8000 ? 1 : 3);
    mpz_clear (sm);
  };
  if (only_planner)
    {
      for (int k = 2; k < argc; k++)
        planner_case ((unsigned) atoi (argv[k]));
      printf ("%d cases, %d FAILED: %s\n", cases, fails,
              fails ? "FAIL" : "ALL OK");
      return fails != 0;
    }

  /* recoding: the stream sums back to s */
  {
    int bad = 0;
    for (int it = 0; it < 200; it++)
      for (int w = GPU_EDW_MIN_W; w <= GPU_EDW_MAX_W; w++)
        {
          mpz_urandomb (s, rs, 1 + it * 37);
          if (it % 7 == 0)
            mpz_mul_2exp (s, s, it);
          if (mpz_sgn (s) == 0)
            mpz_set_ui (s, 1);
          size_t nops;
          uint32_t *o = gpu_edw_recode (s, w, &nops, NULL, NULL);
          mpz_t v;
          mpz_init (v);
          for (size_t k = 0; k < nops; k++)
            {
              mpz_mul_2exp (v, v, o[k] >> GPU_EDW_OP_SHIFT);
              if (!(o[k] & GPU_EDW_OP_NOADD))
                {
                  unsigned e = 2 * (o[k] & GPU_EDW_OP_IDX) + 1;
                  if (e >= (1u << (w - 1)))
                    bad++;
                  if (o[k] & GPU_EDW_OP_NEG)
                    mpz_sub_ui (v, v, e);
                  else
                    mpz_add_ui (v, v, e);
                }
            }
          if (mpz_cmp (v, s) != 0 || (o[0] >> 12) != 0)
            bad++;
          mpz_clear (v);
          free (o);
        }
    printf ("%s recode: 200 x %d scalars sum back\n", bad ? "FAIL" : "ok  ",
            GPU_EDW_MAX_W - GPU_EDW_MIN_W + 1);
    if (bad)
      fails++;
  }

  const unsigned long B1 = quick ? 2000 : 10000;
  mpz_t s1;
  mpz_init (s1);
  __ecm_compute_s (s1, B1, NULL);

  /* solo L 2..32, w 12 (and others), 256 curves */
  for (unsigned L = 2; L <= 32; L += (quick ? 5 : 1))
    {
      setshape (1, L);
      make_N (N, L);
      int w = 12 - (L % 4) * 2;   /* 12, 10, 8, 6 */
      snprintf (name, sizeof name, "solo L=%u", L);
      run_case (name, N, 256, s1, w);
    }
  /* distributed shapes */
  const unsigned dsh[][2] = { {2, 2}, {2, 7}, {4, 4}, {4, 6}, {8, 3}, {8, 8},
                              {16, 2}, {32, 2}, {2, 16}, {4, 13}, {32, 5},
                              {16, 16}, {32, 24} };
  for (auto &sh : dsh)
    {
      if (32 * sh[0] * sh[1] - 4 > gpu_edw_max_bits ())
        {
          printf ("skip TPI=%u L=%u (not in this build)\n", sh[0], sh[1]);
          continue;
        }
      if (quick && sh[0] * sh[1] > 64)
        continue;
      setshape (sh[0], sh[1]);
      make_N (N, sh[0] * sh[1]);
      snprintf (name, sizeof name, "dist TPI=%u L=%u", sh[0], sh[1]);
      mpz_t sm;
      mpz_init (sm);
      __ecm_compute_s (sm, sh[0] * sh[1] > 100 ? 300 : 2000, NULL);
      run_case (name, N, 64, sm, 8, -1, NULL, 3);
      mpz_clear (sm);
    }
  /* windows */
  setshape (1, 21);
  make_N (N, 21);
  for (int w = GPU_EDW_MIN_W; w <= 12; w++)
    {
      snprintf (name, sizeof name, "solo L=21 window");
      run_case (name, N, 128, s1, w, -1, NULL, 2);
    }
  /* edge scalars */
  {
    setshape (1, 11);
    make_N (N, 11);
    const unsigned long small[] = { 1, 2, 3, 4, 5, 7, 8, 1023, 1024, 2047,
                                    2049, 4095, 65536 };
    for (unsigned long v : small)
      for (int w : { 2, 4, 12 })
        {
          mpz_set_ui (s, v);
          snprintf (name, sizeof name, "edge s=%lu", v);
          run_case (name, N, 128, s, w, -1, NULL, 2);
        }
    mpz_set_ui (s, 0);
    mpz_setbit (s, 70001);
    mpz_add_ui (s, s, 1);
    run_case ("edge s=2^70001+1", N, 128, s, 12, -1, NULL, 2);
    mpz_set_ui (s, 0);
    mpz_setbit (s, 70001);
    run_case ("edge s=2^70001", N, 128, s, 6, -1, NULL, 2);
    mpz_urandomb (s, rs, 3000);
    mpz_mul_2exp (s, s, 100);
    run_case ("edge random<<100", N, 128, s, 9, -1, NULL, 2);
  }
  /* factor in the table inversion: N = p q, p = 3 mod 4 */
  for (unsigned L : { 5u, 17u, 32u })
    {
      setshape (1, L);
      make_N (N, L, p, true);
      snprintf (name, sizeof name, "factor-in-inversion solo L=%u", L);
      run_case (name, N, 256, s1, 12, 5, p, 3);
    }
  if (gpu_edw_max_bits () >= 32 * 8 * 4 - 4)
    {
      setshape (8, 4);
      make_N (N, 32, p, true);
      run_case ("factor-in-inversion TPI=8 L=4", N, 64, s1, 8, 40, p, 3);
    }
  /* sub-batches: memory for ~300 curves of L = 11 at w = 8 */
  {
    setshape (1, 11);
    make_N (N, 11);
    size_t per = gpu_edw_bytes_per_curve (32 * 11 - 4, 8);
    char buf[64];
    snprintf (buf, sizeof buf, "%zu", per * 300);
    setenv ("GMPECM_EDW_MEM", buf, 1);
    printf ("choose_w (11 limbs, 1000 curves, %s B) = %d\n", buf,
            gpu_edw_choose_w (32 * 11 - 4, 1000, 0));
    run_case ("sub-batches L=11 (1000 curves, 300 fit)", N, 1000, s1, 8, -1,
              NULL, 6);
    make_N (N, 11, p, true);
    run_case ("sub-batches + factor L=11", N, 1000, s1, 8, 700, p, 4);
    unsetenv ("GMPECM_EDW_MEM");
  }
  unsetenv ("GMPECM_EDW_KERNEL");
  /* planner's own choice */
  for (unsigned bits : { 200u, 330u, 660u, 1000u, 1100u, 3000u, 8000u,
                         16380u, 24572u })
    planner_case (bits);

  printf ("%d cases, %d FAILED: %s\n", cases, fails, fails ? "FAIL" : "ALL OK");
  return fails != 0;
}
